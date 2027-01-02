import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "worker"
spec = importlib.util.spec_from_file_location("worker", TOOLS / "worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def test_old_results_do_not_count_as_done(tmp_path):
    (tmp_path / "a").touch()
    os.utime(tmp_path / "a", (1, 1))
    (tmp_path / "b").touch()
    assert worker.missing(tmp_path, ["a", "b", "c"], time.time() - 60) == ["a", "c"]


def test_the_agent_is_never_to_ask_and_stays_in_its_folder(tmp_path):
    env, options = worker.settings(tmp_path, tmp_path / "python", venv(tmp_path), tmp_path / "seats")
    assert 'approval_policy="never"' in options
    assert 'sandbox_mode="workspace-write"' in options
    assert env["TEMP"].startswith(str(tmp_path))
    assert env["PATH"].startswith(str(tmp_path))


def venv(tmp_path):
    (tmp_path / "Lib" / "site-packages").mkdir(parents=True)
    return tmp_path


def test_a_third_waits_until_a_seat_is_free(tmp_path):
    (tmp_path / "bpy.py").write_text("")
    path = os.pathsep.join([str(TOOLS / "seats"), str(tmp_path)])
    env = {**os.environ, "PYTHONPATH": path, "MRELAY_SEATS": str(tmp_path / "s"), "MRELAY_SEAT_COUNT": "2"}
    hold = "import bpy, sys; print('in', flush=True); sys.stdin.read()"
    run = [sys.executable, "-c", hold]
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "env": env}
    first, second = (subprocess.Popen(run, **pipes) for _ in range(2))
    assert first.stdout.readline().strip() == second.stdout.readline().strip() == b"in"
    third = subprocess.Popen(run, **pipes)
    assert third.stderr.readline()  # says that it waits
    first.kill()  # however it ends, the seat is free again
    assert third.stdout.readline().strip() == b"in"
    for p in (first, second, third):
        p.kill()
        p.communicate()


def test_a_run_keeps_the_tools_it_began_with(tmp_path):
    repo, folder = tmp_path / "repo", tmp_path / "run"
    (repo / "tools").mkdir(parents=True)
    (repo / "src/mrelay/asset").mkdir(parents=True)
    folder.mkdir()
    (repo / "tools/look.py").write_text("old", "utf8")
    own = worker.frozen(folder, repo)
    (repo / "tools/look.py").write_text("new", "utf8")
    assert worker.frozen(folder, repo) == own
    assert (own / "tools/look.py").read_text("utf8") == "old"


def test_finished_work_is_checked_and_the_answer_goes_back(monkeypatch, tmp_path):
    said = {"good": (True, ""), "bad": (False, "头发还不匀")}
    monkeypatch.setattr(worker, "inside", lambda folder, env, options, line: said[line])
    assert worker.refused(tmp_path, {}, [], ["good"]) == []
    assert "头发还不匀" in worker.refused(tmp_path, {}, [], ["good", "bad"])[0]
