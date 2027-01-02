import numpy as np
import pytest

from mrelay.asset import worlds


def edit(part, to, **more):
    return {"part": part, "layer": 0, "pull": [{"turn": 0, "from": [0, 0], "to": [to, 0]}], **more}


def grown():
    tree = worlds.fork({}, "a", worlds.ROOT, [edit("hair", 1), edit("flower", 2)])
    tree = worlds.fork(tree, "b", "a", [edit("hair", 3)], after=1)
    return worlds.fork(tree, "c", "a", [edit("hair", 4), edit("flower", 5)], after=1)


def tos(edits):
    return [(e["part"], e["pull"][0]["to"][0]) for e in edits]


def test_a_future_grows_from_any_moment_and_the_others_stay():
    tree = grown()
    assert tos(worlds.line(tree, "a")) == [("hair", 1), ("flower", 2)]
    assert tos(worlds.line(tree, "b")) == [("hair", 1), ("hair", 3)]
    assert worlds.line(tree, worlds.ROOT) == []


def test_changing_the_past_changes_every_world_that_has_it():
    tree = grown()
    tree["a"]["edits"][0]["pull"][0]["to"][0] = 9
    assert all(tos(worlds.line(tree, n))[0] == ("hair", 9) for n in "abc")


def test_a_world_is_never_written_over():
    with pytest.raises(ValueError, match="不覆盖"):
        worlds.fork(grown(), "a", worlds.ROOT, [])


def test_the_best_of_each_goes_into_one():
    tree = worlds.graft(grown(), "best", "a", {"hair": "b", "flower": "c"})
    assert tos(worlds.line(tree, "best")) == [("hair", 1), ("hair", 3), ("flower", 5)]


def test_what_hangs_on_a_part_cannot_come_from_elsewhere():
    tree = worlds.fork(grown(), "d", "a", [edit("hair", 7, **{"with": ["flower"]})], after=1)
    with pytest.raises(ValueError, match="跟着“hair”走"):
        worlds.graft(tree, "best", "a", {"hair": "d", "flower": "c"})


def test_worlds_lie_apart_only_where_the_drawing_leaves_a_choice():
    one = {"hair": np.zeros((3, 3))}
    other = {"hair": np.array([[0, 0, 0], [0, 0, 0], [0.02, 0, 0]])}
    assert worlds.apart([one, other])["hair"] == pytest.approx([0, 0, 0.01])


def test_a_ring_of_worlds_is_refused():
    tree = {"a": {"from": "b", "edits": []}, "b": {"from": "a", "edits": []}}
    with pytest.raises(ValueError, match="祖先"):
        worlds.line(tree, "a")
