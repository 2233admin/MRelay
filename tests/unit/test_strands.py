import numpy as np
import pytest

from mrelay.character import strands

CENTER = np.array([0, 0, 5.0])


def curtain(radius, low=0.0, high=6.0):
    """Hair all round the back of a head, as points on half a cylinder."""
    turn, z = np.meshgrid(np.radians(np.linspace(-120, 120, 41)), np.linspace(low, high, 31))
    return np.stack([radius * np.sin(turn), radius * np.cos(turn), z], -1).reshape(-1, 3)


def chains(count=5, bones=4):
    return strands.place(curtain(1.5), center=CENTER, top=4.0, count=count, bones=bones)


def test_chains_run_down_the_hair_and_match_on_both_sides():
    made = chains()
    assert [c["at"] for c in made] == pytest.approx([-c["at"] for c in made[::-1]])
    for chain, other in zip(made, made[::-1], strict=True):
        assert (np.diff(chain["joints"][:, 2]) < 0).all()
        assert chain["joints"] == pytest.approx(other["joints"] * [-1, 1, 1], abs=1e-6)


def test_weights_sum_to_one_with_four_bones_and_the_root_stays_on_the_head():
    points = curtain(1.5)
    weight = strands.weigh(points, chains(), center=CENTER)
    assert weight.sum(1) == pytest.approx(1)
    assert (weight > 0).sum(1).max() <= 4
    assert (weight[points[:, 2] > 4.6, 0] == 1).all()
    assert (weight[points[:, 2] < 3.0, 0] == 0).all()


def test_the_inner_layer_gets_the_weights_of_the_outer_one_over_it():
    made = chains()
    inner, outer = (strands.weigh(curtain(r), made, center=CENTER) for r in (1.2, 1.5))
    assert inner == pytest.approx(outer)


@pytest.mark.parametrize("count, bones", [(1, 1), (1, 3), (2, 1), (4, 2)])
def test_small_rigs_work_and_names_are_unique(count, bones):
    made = chains(count, bones)
    assert strands.weigh(curtain(1.5), made, center=CENTER).shape[1] == 1 + count * bones
    names = [n for row in strands.names("hang", made) for n in row]
    assert len(set(names)) == count * bones


def test_hair_above_the_root_height_is_refused():
    with pytest.raises(ValueError, match="骨链"):
        strands.place(curtain(1.5, low=5.0), center=CENTER, top=4.0, count=3, bones=2)


def test_a_chain_between_two_pigtails_is_left_out():
    p = curtain(1.5)
    turn = strands.around(p, CENTER, False)
    tails = p[(np.abs(turn) > 60) & (np.abs(turn) < 80)]
    made = strands.place(tails, center=CENTER, top=4.0, count=3, bones=2)
    assert len(made) == 2 and made[0]["at"] == pytest.approx(-made[1]["at"])
    assert strands.weigh(tails, made, center=CENTER).sum(1) == pytest.approx(1)
    assert strands.names("hang", made)[0][0].endswith(".R")
    behind = p[np.abs(turn) > 100]
    with pytest.raises(ValueError, match="骨链"):
        strands.place(behind, center=CENTER, top=4.0, count=1, bones=2)
