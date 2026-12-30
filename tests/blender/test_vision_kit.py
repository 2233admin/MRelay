# SPDX-License-Identifier: GPL-3.0-only
"""Tools of others: pinned, checked, fetched when they are missing, run without a window."""

import hashlib
import io
import os
import threading
import time
import zipfile
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from test_groom_author import call, ok  # noqa: E402


def use(**told):
    """As a person does it: no agent may."""
    from mrelay.core.ops import REGISTRY

    return REGISTRY.invoke("vision.use", told, bpy.context, actor="human")


def packed(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


@pytest.fixture
def tool(tmp_path, monkeypatch):
    """A library that comes packed."""
    from mrelay.vision import kit

    files = {"onnxruntime/__init__.py": b"here = True", "LICENSE": b"theirs"}
    raw = packed(files)
    made = replace(
        kit.TOOLS["ONNX"],
        sha256=hashlib.sha256(raw).hexdigest(),
        hosts=("a.test", "b.test"),
        urls=("https://down.a.test/x.whl", "https://a.test/x.whl"),
    )
    monkeypatch.setitem(kit.TOOLS, "ONNX", made)
    monkeypatch.setattr(kit, "root", lambda: tmp_path / "tools")
    kit._NOW.clear()
    return raw


class Line:
    """A connection that gives prepared answers."""

    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def __call__(self, target, timeout):
        self.host = target.host
        return self

    def request(self, method, path, body=None, headers=None):
        self.asked.append((method, self.host, path))

    def getresponse(self):
        self.status, self.headers, body = self.answers.pop(0)
        self.body = io.BytesIO(body)
        return self

    def read(self, n):
        return self.body.read(n)

    def getheaders(self):
        return list(self.headers.items())

    def close(self):
        pass


def test_a_missing_tool_is_fetched_checked_and_kept_apart(tool, tmp_path):
    from mrelay.core import egress
    from mrelay.vision import kit

    made, on = kit.TOOLS["ONNX"], egress.Policy(online_access=lambda: True)
    assert not ok("vision.tools").outputs["tools"]["ONNX"]["ready"]
    line = Line([(500, {}, b""), (302, {"Location": "https://cdn.b.test/y"}, b""), (200, {}, tool)])
    raw = kit.download(on, made, line)
    assert [a[1] for a in line.asked] == [
        "down.a.test",
        "a.test",
        "cdn.b.test",
    ]  # the second place, passed on
    kit.unpack(raw, made, kit.root() / "ONNX")
    told = ok("vision.tools").outputs["tools"]["ONNX"]
    assert told["ready"] and str(tmp_path) in told["folder"] and told["licence"] == "MIT"
    one = replace(made, urls=made.urls[1:])
    for place in ("https://c.test/y", "http://b.test/y", "https://evil-b.test/y"):
        with pytest.raises(ValueError, match="没登记"):
            kit.download(on, one, Line([(302, {"Location": place}, b"")]))
    with pytest.raises(egress.EgressDenied):  # Blender's own switch has the last word
        kit.download(egress.Policy(), one, Line([]))


def test_what_is_not_what_was_pinned_is_not_installed(tool, tmp_path):
    from mrelay.vision import kit

    made, home = kit.TOOLS["ONNX"], kit.root() / "ONNX"
    with pytest.raises(ValueError, match="校验值"):
        kit.unpack(tool + b"x", made, home)
    for name in ("a/../../x.py", "/x.py", "C:/x.py"):
        bad = packed({"onnxruntime/__init__.py": b"", name: b"x"})
        with pytest.raises(ValueError, match="越界"):
            kit.unpack(bad, replace(made, sha256=hashlib.sha256(bad).hexdigest()), home)
    assert kit.folder_of("ONNX") is None and not list(home.glob("*/*"))
    kit.unpack(b"net", replace(made, main="model.onnx", sha256=hashlib.sha256(b"net").hexdigest()), home)
    assert [p.name for p in home.glob("*/*")] == ["model.onnx"]  # one file that is not packed


def test_an_agent_has_to_ask_before_a_download(tool):
    from mrelay.core import tiers
    from mrelay.core.ops import REGISTRY

    assert tiers.decide("自动执行", REGISTRY.get("vision.fetch").effect, False) == tiers.PENDING
    result = call("vision.fetch", name="ONNX")
    assert not result.ok and "联网" in result.message


def test_only_a_person_says_which_program_runs(tool, tmp_path):
    from mrelay.core.ops import REGISTRY
    from mrelay.vision import kit

    own = tmp_path / "own"
    (own / "Scripts").mkdir(parents=True)
    (own / "Scripts/python.exe").write_bytes(b"")
    told = {"name": "ONNX", "folder": str(own)}
    result = REGISTRY.invoke(
        "vision.use", told, bpy.context, actor="agent", tier="完全访问", project_root=tmp_path
    )
    assert not result.ok and kit.folder_of("ONNX") is None
    assert use(**told).ok
    assert kit.folder_of("ONNX") == own and kit.runner() == (own / "Scripts/python.exe", {})
    result = use(name="深度", folder=str(own))
    assert not result.ok and "model.onnx" in result.message


def test_the_pinned_one_takes_the_place_of_ones_own_only_when_asked(tool, tmp_path, monkeypatch):
    from mrelay.vision import kit

    own = tmp_path / "own"
    (own / "onnxruntime").mkdir(parents=True)
    (own / "onnxruntime/__init__.py").write_bytes(b"mine = True")
    assert use(name="ONNX", folder=str(own)).ok
    monkeypatch.setattr(kit, "download", lambda *a: tool)
    monkeypatch.setattr(kit, "bpy", SimpleNamespace(app=SimpleNamespace(online_access=True)))
    said = ok("vision.fetch", name="ONNX").message
    assert "pinned" in said and kit.folder_of("ONNX") == own
    ok("vision.fetch", name="ONNX", pinned=True)
    assert kit.folder_of("ONNX") == kit.root() / "ONNX" / kit.TOOLS["ONNX"].version
    assert (own / "onnxruntime/__init__.py").read_bytes() == b"mine = True"  # it is left alone
    monkeypatch.setattr(kit, "download", None)
    assert ok("vision.fetch", name="ONNX", pinned=True).message == "ONNX 已经有了"  # nothing twice


def test_the_other_python_finds_what_an_extension_brought(tmp_path, monkeypatch):
    from mrelay.vision import kit

    (tmp_path / "their_library").mkdir()
    (tmp_path / "their_library/__init__.py").write_text("here = 7", "utf-8")
    with pytest.raises(ValueError, match="their_library"):
        kit.python("their_library")
    monkeypatch.syspath_prepend(str(tmp_path))
    own, more = kit.python("their_library")
    args = ["-c", "import their_library; print(their_library.here)"]
    code, text = kit.run(own, args, feature="test", folder=tmp_path, env=more)
    assert (code, text.strip()) == (0, "7")


def test_a_process_is_ended_whatever_happens(tmp_path):
    from mrelay.core import procenv
    from mrelay.vision import kit

    slow = kit.start(kit.python()[0], ["-c", "import time; time.sleep(60)"], feature="test", folder=tmp_path)
    before = time.monotonic()
    with pytest.raises(ValueError, match="没跑完"):
        kit.end(slow, 1)
    assert slow.poll() is not None and time.monotonic() - before < 10
    done = kit.start(kit.python()[0], ["-c", "print(1)"], feature="test", folder=tmp_path)
    assert kit.end(done, 30) == (0, "1" + os.linesep)
    assert slow not in procenv._JOBS and done not in procenv._JOBS  # nothing is left open


def test_two_at_once_do_not_get_into_each_others_way(tool, tmp_path, monkeypatch):
    from mrelay.blender import prefs
    from mrelay.vision import eye, kit

    own = tmp_path / "own"
    own.mkdir()
    (own / "model.onnx").write_bytes(b"net")
    assert use(name="深度", folder=str(own)).ok
    worker = own / "worker.py"
    worker.write_text(
        "import sys, time, numpy as np\n"
        "with np.load(sys.argv[2]) as p:\n"
        "    got = {k: p[k][..., 0] for k in p.files}\n"
        "time.sleep(0.5)\nnp.savez(sys.argv[3], **got)\n",
        "utf-8",
    )
    monkeypatch.setattr(eye, "WORKER", worker)
    monkeypatch.setattr(kit, "runner", kit.python)
    given = [np.full((8, 9, 3), k / 7, np.float32) for k in range(3)]
    out = [None] * 3

    def one(k):
        out[k] = eye.ask({"a": given[k], "b": given[0]})

    threads = [threading.Thread(target=one, args=(k,)) for k in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for k in range(3):
        assert np.allclose(out[k]["a"], k / 7) and np.allclose(out[k]["b"], 0) and out[k]["a"].shape == (8, 9)
    home = prefs.log_dir() / "vision" / "depth"
    assert not list(home.glob("run-*")) + list(home.glob("part-*")) and list(home.glob("seen-*.npy"))
    # another model is asked again
    (own / "model.onnx").write_bytes(b"a better net")
    worker.write_text(worker.read_text("utf-8").replace("[..., 0]", "[..., 0] + 1"), "utf-8")
    assert np.allclose(eye.ask({"b": given[0]})["b"], 1)
