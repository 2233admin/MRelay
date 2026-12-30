from collections import Counter

import numpy as np
import pytest

from mrelay.character import hair, shell

CENTER = [0, 0, 5.0]


def cap(count=9):
    """Flow lines from a parting along y down round the back of a ball, her left to her right."""
    out = []
    for turn in np.radians(np.linspace(-100, 100, count)):
        side = np.array([-np.sin(turn), np.cos(turn), 0])
        root = [0, 0.6 * (1 - abs(turn) / np.radians(100)), 6.5]
        out.append(
            [
                root,
                *[(side * r + [0, 0, z]).tolist() for r, z in ((1.0, 6.2), (1.5, 5.2), (1.6, 4), (1.7, 2.5))],
            ]
        )
    return out


def spec(**more):
    lock = {"faces": 2, "tips": [{"share": 0.6}, {"share": 0.4, "length": 0.8, "aside": 0.2}]}
    half = lambda name: {"name": name, "locks": [lock | {"name": f"{name}{k}"} for k in range(3)], "cuts": [0.5, 0.6, 0.5]}  # noqa: E731, E501  # fmt: skip
    return {
        "guides": cap(),
        "sections": [half("L") | {"guides": [0, 4]}, half("R") | {"guides": [4, 8]}],
    } | more


def edges(faces):
    return Counter(tuple(sorted(e)) for f in faces for e in zip(f, (*f[1:], f[0]), strict=True))


@pytest.mark.parametrize("more", [{}, {"parting": True}, {"flips": [{"lock": "L1", "at": 0.4}]}])
def test_the_sheet_is_one_closed_surface(more):
    verts, faces, _, owner, measured = shell.build(**spec(**more), center=CENTER)
    assert set(edges(faces).values()) == {2}
    assert set(np.ravel([v for f in faces for v in f])) == set(range(len(verts)))
    assert np.isfinite(verts).all()
    # Every edge has its two faces going opposite ways, so the outside is outside everywhere.
    ways = Counter(e for f in faces for e in zip(f, (*f[1:], f[0]), strict=True))
    assert set(ways.values()) == {1}
    reached, near = {0}, {}
    for a, b in edges(faces):
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    edge = [0]
    while edge:
        edge = [v for u in edge for v in near[u] if v not in reached and not reached.add(v)]
    assert len(reached) == len(verts)  # one piece, not strands stuck into each other
    assert len(owner) == measured["faces"]
    assert measured["groups"] == ["L"] * 3 + ["R"] * 3


def test_only_a_flip_brings_triangles_and_the_rest_stays_put():
    plain = shell.build(**spec(), center=CENTER)
    assert all(len(f) == 4 for f in plain[1])
    lifted = shell.build(**spec(flips=[{"lock": "R1", "at": 0.4, "lift": 0.5}]), center=CENTER)
    assert 0 < sum(len(f) == 3 for f in lifted[1]) <= 8
    n = len(plain[0]) // 2
    here = {tuple(np.round(p, 6)) for p in lifted[0]}
    assert sum(tuple(np.round(p, 6)) in here for p in plain[0][:n]) >= n - 4


def test_squares_keep_their_size_and_a_lock_follows_its_path():
    path = [[-1.7, 0.5, 3.6], [-2.2, 0.6, 3.0], [-2.9, 0.6, 2.7], [-3.4, 0.6, 3.0]]
    made = spec()
    made["sections"][1]["locks"][1] = made["sections"][1]["locks"][1] | {"path": path}
    verts, *_, measured = shell.build(**made, center=CENTER, step=0.4)
    assert measured["square"] < 1.6
    assert np.linalg.norm(verts - path[-1], axis=1).min() < 0.25
    assert np.linalg.norm(shell.build(**spec(), center=CENTER)[0] - path[-1], axis=1).min() > 1


def test_mistakes_are_named():
    bad = spec()
    bad["sections"][0]["cuts"] = [0.5]
    with pytest.raises(ValueError, match="cuts"):
        shell.build(**bad, center=CENTER)
    with pytest.raises(ValueError, match="首尾相接"):
        shell.build(cap(), [spec()["sections"][0], spec()["sections"][0]], center=CENTER)
    with pytest.raises(ValueError, match="flips"):
        shell.build(**spec(flips=[{"lock": "nobody"}]), center=CENTER)


def test_restyle_moves_a_sheet_with_its_paths():
    made = spec()
    made["sections"][0]["locks"][0] = made["sections"][0]["locks"][0] | {"path": cap()[0][-3:]}
    style = {"center": CENTER, "pivot": 5.0, "pieces": {"Hair.Whole": {"shell": made}}}
    short = hair.restyle(style, length=0.5)["Hair.Whole"]["shell"]
    assert short["guides"][0][-1][2] == pytest.approx(3.75)
    assert short["sections"][0]["locks"][0]["path"][-1][2] == pytest.approx(3.75)
