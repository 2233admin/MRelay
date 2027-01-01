# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pytest

from mrelay.asset import outline


def ball(wide=1.0, deep=1.2, around=48, rows=32, chin=5.0, far=2.0):
    """A head like an egg from its chin to 2.5 above, sized by the way from eye to chin; the front is -y."""
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, around), np.linspace(0, np.pi, rows), indexing="ij")
    across, along = wide * np.sin(b) * np.sin(a), -deep * np.sin(b) * np.cos(a)
    p = np.stack([across, along, 1.25 - 1.25 * np.cos(b)], -1)
    p = p * far + [0, 0, chin]
    one, two = (p[:-1, :-1], p[1:, :-1], p[1:, 1:]), (p[:-1, :-1], p[1:, 1:], p[:-1, 1:])
    return np.concatenate([np.stack(q, 2).reshape(-1, 3, 3) for q in (one, two)])


def drawn(wide=1.0, chin=300, far=100, middle=200):
    y, x = np.mgrid[:400, :400] + 0.5
    return ((x - middle) / (wide * far)) ** 2 + ((chin - y) / far / 1.25 - 1) ** 2 < 1


def test_a_head_like_its_drawing_has_nothing_to_report():
    own = outline.of_shape(ball(), 5.0, 2.0, 0)
    found = outline.widths(own, outline.of_mask(drawn(), 300, 100, 200))
    assert "脸颊" in found and "脖子" not in found  # an egg has no neck: not measured, not passed
    assert max(map(abs, found.values())) < 0.03


@pytest.mark.parametrize("wide", [0.9, 1.15])
def test_it_says_which_way_and_how_much(wide):
    own = outline.of_shape(ball(wide), 5.0, 2.0, 0)
    found = outline.widths(own, outline.of_mask(drawn(), 300, 100, 200))
    assert all(v == pytest.approx(wide - 1, abs=0.03) for v in found.values())


def test_size_and_place_of_the_head_do_not_matter():
    one = outline.of_shape(ball(), 5.0, 2.0, 0)
    two = outline.of_shape(ball(chin=0.3, far=0.1), 0.3, 0.1, 0)
    assert np.allclose(one, two, equal_nan=True)


def test_ears_are_left_out():
    ear = np.array([[[0.9, 0.1, 0.7], [1.5, 0.3, 1.2], [0.9, 0.1, 1.3]]]) * 2 + [0, 0, 5.0]
    head = np.concatenate([ball(), ear, ear * [-1, 1, 1]])
    there = outline.ears(head, 5.0, 2.0, 0.4)
    assert there.any() and outline.UP[there].min() > 0.5 and outline.UP[there].max() < 1.45
    assert not outline.ears(ball(), 5.0, 2.0, 0.0).any()
    own, flat = outline.of_shape(head, 5.0, 2.0, 0), outline.of_mask(drawn(), 300, 100, 200)
    with_ears, without = outline.widths(own, flat), outline.widths(own, flat, there)
    assert with_ears["眼睛两侧"] > 0.1
    assert max(map(abs, without.values())) < 0.03


def test_the_profile_is_laid_on_at_the_nose():
    def side(chin_back=0.0, shift=0.0):
        up = outline.UP
        front = -1 - 0.2 * np.exp(-(((up - 0.65) / 0.05) ** 2)) + chin_back * (up < 0.2) + shift
        return np.array([up, front, np.ones(len(up)) + shift])

    assert all(v == pytest.approx(0, abs=1e-9) for v in outline.profile(side(shift=0.3), side()).values())
    found = outline.profile(side(chin_back=0.1), side())
    assert found["下巴"] == pytest.approx(-0.1) and found["额头"] == pytest.approx(0)


def test_a_copied_face_is_nearer_than_another_one():
    def face(wide):
        return tuple(outline.of_shape(ball(wide), 5.0, 2.0, axis) for axis in (0, 1))

    assert outline.unlike(face(1.0), face(1.0)) == 0
    assert outline.unlike(face(1.0), face(1.02)) < 0.05 < outline.unlike(face(1.0), face(1.2))


def test_a_flat_crown_is_seen_on_a_large_head():
    up = outline.UP
    round_ = np.sqrt(np.clip(1 - ((up - 1.5) / 1.5) ** 2, 0, None))
    round_[(up < 0) | (up > 3)] = np.nan
    flat = np.where(up > 2.3, np.fmax(round_, 0.84), round_)
    good, bad = (np.array([up, -q - 0.3 * np.exp(-(((up - 0.65) / 0.05) ** 2)), q]) for q in (round_, flat))
    assert max(map(abs, outline.profile(good, good).values())) == 0
    found = outline.profile(bad, good)
    assert found["头顶前"] > 0.05 and found["头顶后"] > 0.05 and abs(found["后脑"]) < 0.01


def test_a_forehead_before_the_nose_is_found():
    up = outline.UP
    nose = -0.3 * np.exp(-(((up - 0.65) / 0.05) ** 2))
    flat, bulge = (
        np.array([up, nose - b * np.exp(-(((up - 1.5) / 0.3) ** 2)), up * 0 + 1]) for b in (0.1, 0.4)
    )
    assert outline.forehead(flat) < -0.15 and outline.forehead(bulge) > 0.05
