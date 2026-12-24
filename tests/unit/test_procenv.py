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
