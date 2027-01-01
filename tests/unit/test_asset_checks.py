# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path

import pytest

from mrelay.asset import checks, steps

PAGE = Path(__file__).parents[2] / "docs" / "检查规范.md"


@pytest.mark.parametrize("check", checks.TABLE, ids=lambda c: c.code)
def test_every_gate_was_set_between_measured_models(check):
    assert len(check.good) >= 2, f"{check.code}：至少量两个做得好的模型，写进 good"
    assert check.bad, f"{check.code}：至少量一个被退回的模型，写进 bad"
    assert not [k for k, v in check.good.items() if check.fails(v)], f"{check.code}：门槛拦下了好模型"
    assert all(check.fails(v) for v in check.bad.values()), f"{check.code}：门槛放过了坏模型"
    assert check.fix and check.step in ("", *steps.NAMES)


def test_codes_are_unique_and_the_page_is_up_to_date():
    assert len(checks.BY_CODE) == len(checks.TABLE)
    text = PAGE.read_text("utf-8")
    assert checks.written(text) == text, "检查表改了，跑 python src/mrelay/asset/checks.py 更新文档"


def test_a_finding_says_what_where_and_how_to_mend():
    sunk = [checks.found("EYE_HOLLOW", 0.2, where=[0, 0, 1])]
    (said,) = checks.judged(sunk)
    assert (
        said.startswith("[EYE_HOLLOW]")
        and "20.0%" in said
        and f"{checks.BY_CODE['EYE_HOLLOW'].gate:.1%}" in said
        and "[0, 0, 1]" in said
    )
    assert checks.judged(sunk, "real") == []  # a real face has hollows
    slit = [checks.found("MOUTH_SLIT", 0.1)]
    assert checks.judged(slit) == [] and len(checks.judged(slit, level=checks.TELL)) == 1


def test_a_step_back_is_named_even_if_it_still_passes():
    before, now = (
        {"BROW_BOW": 0.05, "RING_EYE/左眼": 7},
        {
            "BROW_BOW": 0.1,
            "RING_EYE/左眼": 7,
            "EAR_CREASE": 1,
        },
    )
    (said,) = checks.worse(before, now)
    assert said.startswith("[BROW_BOW]") and "5.0% → 10.0%" in said
    assert checks.worse(now, before) == []
