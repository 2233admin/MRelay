# SPDX-License-Identifier: GPL-3.0-only
import pytest

from mrelay.asset import tries


def test_a_row_keeps_its_time_and_what_was_said(tmp_path):
    tries.add(tmp_path, {"try": 1, "met": [0.5]}, now=100)
    assert tries.add(tmp_path, {"try": 2, "met": [0.7]}, now=190)["took"] == 90
    tries.judge(tmp_path, 2, False, "脸不像")
    first, second = tries.read(tmp_path)
    assert first["good"] is None and (second["good"], second["words"]) == (False, "脸不像")
    with pytest.raises(ValueError, match="没有第 3 次"):
        tries.judge(tmp_path, 3, True, "可以")
    with pytest.raises(ValueError, match="原话"):
        tries.judge(tmp_path, 1, True, " ")
