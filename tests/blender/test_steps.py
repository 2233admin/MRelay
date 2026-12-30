"""tools/steps.py: a list of steps in a process without a window."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("bpy")
TOOL = Path(__file__).resolve().parents[2] / "tools" / "steps.py"

# Blender prints what a script raises and ends well all the same; only an exit it is told counts.
AS_BLENDER = """
import runpy, sys, traceback
tool, sys.argv = sys.argv[1], sys.argv[1:]
try:
    runpy.run_path(tool, run_name="__main__")
except Exception:
    traceback.print_exc()
"""
# An operation that works and says no, as groom.versus does, and one that fails.
WITH_A_NO = """
import runpy, sys
from pathlib import Path
tool, sys.argv = sys.argv[1], sys.argv[1:]
sys.path.insert(0, str(Path(tool).resolve().parents[1] / "src"))
import bpy, addon_utils
addon_utils.enable("mrelay", default_set=True)
from mrelay.core.ops import REGISTRY, Operation, Result
REGISTRY.add(Operation("groom.no", "", "", lambda c, v: Result(True, "不过", {"passed": False})))
REGISTRY.add(Operation("groom.broken", "", "", lambda c, v: Result(False, "坏了", {})))
runpy.run_path(tool, run_name="__main__")
"""


def run(*args, given=None, script=None):
    """`script` starts the tool in its own way; what it prints before that is no answer."""
    told = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONUTF8": "1"}
    done = subprocess.run(
        [sys.executable, *(["-c", script] if script else []), TOOL, *map(str, args)],
        input=given,
        env=told,
        capture_output=True,
        encoding="utf-8",
        timeout=100,
    )
    return done, [json.loads(s) for s in done.stdout.splitlines() if not script or s.startswith("{")]


def test_steps_run_until_one_fails_and_only_a_whole_run_is_saved(tmp_path):
    steps = [
        ["vision.tools"],
        ["vision.tools", {}],
        ["groom.cap", {"locks": {"一": [0, 1, 1]}, "look": False}],
        ["vision.tools", {}],
    ]
    (tmp_path / "steps.json").write_text(json.dumps(steps), "utf-8")
    done, rows = run(tmp_path / "steps.json", "--save", tmp_path / "no.blend", "--project", tmp_path)
    assert done.returncode == 1, done.stderr[-600:]
    assert [r["ok"] for r in rows] == [True, True, False] and not (tmp_path / "no.blend").exists()
    log = (tmp_path / ".mrelay" / "runs.jsonl").read_text("utf-8").splitlines()
    assert len(log) == 3 and all('"agent"' in s for s in log)


def test_a_whole_run_is_saved_and_nothing_else_is_said(tmp_path):
    out = tmp_path / "new" / "yes.blend"
    done, rows = run(
        "-", "--save", out, "--project", tmp_path, "--list", "groom.re", given='["vision.tools"]'
    )
    assert done.returncode == 0, done.stderr[-600:]
    assert out.stat().st_size > 10000 and rows[-1]["ok"] and rows[-1]["op"] == "vision.tools"
    assert "groom.read" in [r["op"] for r in rows]


def test_an_unknown_step_is_named(tmp_path):
    done, rows = run("-", "--project", tmp_path, given='[["groom.nothing", {}]]')
    assert done.returncode and not rows and "groom.nothing" in done.stderr


def test_a_file_that_is_not_there_is_an_error_in_blender_too(tmp_path):
    done, _ = run("-", "--file", tmp_path / "none.blend", given='["vision.tools"]', script=AS_BLENDER)
    assert done.returncode == 1 and "none.blend" in done.stderr


def test_a_file_that_cannot_be_saved_is_an_error_in_blender_too(tmp_path):
    (tmp_path / "x").write_text("a file, not a folder")
    out = tmp_path / "x" / "o.blend"
    done, rows = run("-", "--save", out, "--project", tmp_path, given='["vision.tools"]', script=AS_BLENDER)
    assert rows and done.returncode == 1


@pytest.mark.parametrize("more", [(), ("--keep-going",)])
def test_a_step_that_does_not_pass_stops_the_list(tmp_path, more):
    out, steps = tmp_path / "o.blend", '["groom.no", "vision.tools"]'
    done, rows = run("-", "--save", out, "--project", tmp_path, *more, given=steps, script=WITH_A_NO)
    assert len(rows) == (2 if more else 1), done.stderr[-400:]
    assert out.exists() == bool(more) and done.returncode == (0 if more else 1)


def test_a_step_that_fails_always_stops_the_list(tmp_path):
    out, steps = tmp_path / "o.blend", '["groom.broken", "vision.tools"]'
    done, rows = run("-", "--save", out, "--project", tmp_path, "--keep-going", given=steps, script=WITH_A_NO)
    assert len(rows) == 1 and not out.exists() and done.returncode == 1, done.stderr[-400:]
