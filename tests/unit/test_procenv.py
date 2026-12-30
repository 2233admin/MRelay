import ast
import json
import sys
from pathlib import Path

import pytest

from mrelay.core import audit, procenv

SOURCE = {
    "PATH": "/bin",
    "HOME": "/h",
    "TRIPO_API_KEY": "s1",
    "OPENAI_API_KEY": "s2",
    "HTTP_PROXY": "http://evil",
    "Path": "C:\\x",
}


def test_env_allowlist_drops_secrets():
    env = procenv.build_env(SOURCE, {"MODEL_TOKEN": "t"})
    assert env == {"PATH": "/bin", "HOME": "/h", "Path": "C:\\x", "MODEL_TOKEN": "t"}


def test_env_extra_allow():
    assert "HTTP_PROXY" in procenv.build_env(SOURCE, allow=frozenset({"http_proxy"}))


@pytest.mark.parametrize("program, reason", [("python", "absolute"), (sys.executable, "not registered")])
def test_denied(tmp_path, program, reason):
    p = procenv.Policy(log_path=tmp_path / "p.jsonl")
    with pytest.raises(procenv.ProcessDenied, match=reason):
        procenv.spawn(p, [program], feature="t")
    assert audit.read(p.log_path)[-1]["decision"] == "denied"


def test_spawn_registered_program(tmp_path):
    exe = Path(sys.executable)
    p = procenv.Policy(programs=frozenset({exe}), log_path=tmp_path / "p.jsonl")
    proc = procenv.spawn(
        p,
        [str(exe), "-I", "-c", "import os,json;print(json.dumps(sorted(os.environ)))"],
        feature="t",
        env_extra={"MODEL_TOKEN": "tok"},
        source_env=SOURCE,
    )
    out, _ = proc.communicate(timeout=30)
    keys = json.loads(out)
    assert "TRIPO_API_KEY" not in keys and "MODEL_TOKEN" in keys
    text = p.log_path.read_text()
    assert "tok" not in text and "MODEL_TOKEN" in text


def test_stop_kills_child_tree(tmp_path):
    exe = Path(sys.executable)
    p = procenv.Policy(programs=frozenset({exe}), log_path=tmp_path / "p.jsonl")
    proc = procenv.spawn(
        p, [str(exe), "-I", "-c", "import time;time.sleep(60)"], feature="t", source_env=SOURCE
    )
    assert procenv.stop(proc, timeout=0.2) is not None
    assert proc.poll() is not None
    assert procenv.stop(proc) == proc.returncode


def test_a_link_is_started_as_it_is_only_where_it_was_registered(tmp_path):
    """On Linux the python of an environment is a link; what it points to does not know its packages."""
    exe, link = Path(sys.executable).resolve(), tmp_path / "python"
    try:
        link.symlink_to(exe)
    except OSError:
        pytest.skip("this account may not make links")
    assert procenv.resolve(procenv.Policy(programs=frozenset({link})), link) == link
    assert procenv.resolve(procenv.Policy(programs=frozenset({exe})), link) == exe
    other = tmp_path / "other"
    other.write_text("")
    link.unlink()
    link.symlink_to(other)
    with pytest.raises(procenv.ProcessDenied):
        procenv.resolve(procenv.Policy(programs=frozenset({exe})), link)


def test_one_library_is_pinned_once():
    """The Studio's local image tools and `vision` fetch the same onnxruntime, whoever asks first."""
    home = Path(procenv.__file__).parents[1]

    def texts(name):
        tree = ast.parse((home / name).read_text("utf-8"))
        return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}

    ours, theirs = texts("vision/kit.py"), texts("infheart/src/studio/image_edit/local_ai/catalog.py")
    wheel = "onnxruntime_directml-1.24.4-cp313-cp313-win_amd64.whl"
    assert all(any(t.endswith(wheel) for t in those) for those in (ours, theirs))
    assert len({t for t in ours & theirs if len(t) == 64}) == 1  # and the same sum
