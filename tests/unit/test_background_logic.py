"""Background build: job ids, the fixed command line and job states. Pure Python."""

from pathlib import Path

import pytest

from mrelay.agent.background import logic


def test_argv_is_fixed_script_with_two_paths_only(tmp_path):
    binary = str(tmp_path / "blender")
    worker = Path("/pkg/worker.py")
    spec, out = tmp_path / "spec.json", tmp_path / "result.blend"
    cmd = logic.argv(binary, worker, spec, out)
    assert cmd[0] == binary
    assert cmd[cmd.index("-P") + 1] == str(worker)
    assert cmd[-2:] == [str(spec), str(out)]
    assert "--python-expr" not in cmd and "--python" not in cmd


def test_relative_binary_is_refused(tmp_path):
    with pytest.raises(ValueError):
        logic.argv("blender", Path("/pkg/worker.py"), tmp_path / "s", tmp_path / "o")


@pytest.mark.parametrize("seed", range(20))
def test_new_job_ids_are_valid_and_distinct(seed):
    ids = {logic.new_job() for _ in range(50)}
    assert len(ids) == 50
    assert all(logic.valid_job(i) for i in ids)


@pytest.mark.parametrize("bad", ["", "../x", "ABCDEF123456", "abc", "0123456789ab0"])
def test_invalid_job_ids_are_refused(bad):
    assert not logic.valid_job(bad)


def test_state_transitions():
    assert logic.state(None, False) == "running"
    assert logic.state(None, True) == "running"
    assert logic.state(0, True) == "done"
    assert logic.state(0, False) == "failed"
    assert logic.state(1, True) == "failed"
    assert logic.state(-9, False) == "failed"
