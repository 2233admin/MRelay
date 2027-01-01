# SPDX-License-Identifier: GPL-3.0-only
import pytest

from mrelay.asset import moments


def test_lanes_are_cut_where_a_part_changes():
    rows = [
        {"parts": {"head": "a"}},
        {"parts": {"head": "a", "hair": "x"}},
        {"parts": {"head": "b", "hair": "x"}},
    ]
    assert moments.lanes(rows) == {"head": [("a", 0, 1), ("b", 2, 2)], "hair": [("x", 1, 2)]}


def test_parts_of_two_moments_are_mixed():
    now, then = {"head": "b", "hair": "y"}, {"head": "a"}
    assert moments.mixed(now, then, ["head"]) == {"head": "a", "hair": "y"}
    assert moments.mixed(now, then, []) == {"head": "a"}  # there was no hair yet
    with pytest.raises(ValueError, match="没有 shoe"):
        moments.mixed(now, then, ["shoe"])


def test_moments_are_numbered_and_only_added(tmp_path):
    assert [moments.add(tmp_path, {"parts": {}, "note": n})["number"] for n in "ab"] == [1, 2]
    assert moments.find(moments.read(tmp_path), 2)["note"] == "b"
    with pytest.raises(ValueError, match="没有第 3 步"):
        moments.find(moments.read(tmp_path), 3)
