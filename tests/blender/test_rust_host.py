import json

import bpy
import pytest


@pytest.fixture
def host(enabled, tmp_path, monkeypatch):
    from mrelay.agent import rust_host

    monkeypatch.setattr(rust_host, "_launched", True)
    monkeypatch.setenv("MRELAY_PROJECT", str(tmp_path))
    return rust_host


def test_find_and_run(host):
    ok, text, changed, _ = host._call(None, "{}", "hair", False)
    assert ok and not changed and "character.hair" in text
    ok, text, changed, _ = host._call("character.base", json.dumps({"height": 1.0}), None, False)
    assert ok and changed, text
    assert "Doll.Body" in bpy.data.objects


def test_read_only_keeps_edits_out(host):
    ok, _, changed, _ = host._call("character.base", "{}", None, True)
    assert not ok and not changed
    ok, *_ = host._call("scene.context", "{}", None, True)
    assert ok


def test_components_are_checked(host, tmp_path, monkeypatch):
    if not host.available():
        pytest.skip("no Rust build for this platform")
    folder = tmp_path / host.folder().name
    folder.mkdir()
    for path in host.components():
        (folder / path.name).write_bytes(path.read_bytes() + b"x")
    (tmp_path / "SHA256SUMS").write_text((host.BIN / "SHA256SUMS").read_text())
    monkeypatch.setattr(host, "BIN", tmp_path)
    assert not host.available()
