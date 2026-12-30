"""Tripo's application keys come from a file on this computer; without it there is no such login."""

import base64
import json

import pytest


@pytest.fixture
def ask(enabled):
    from mrelay.infheart.src.studio.account.tripo_dcc import app_credentials_for

    return app_credentials_for


def test_none_without_the_file(ask, tmp_path, monkeypatch):
    monkeypatch.setenv("MRELAY_TRIPO_APP", str(tmp_path / "none.json"))
    assert ask("cn", "production") is None


@pytest.mark.parametrize("text", ("", "[]", '{"cn/production": {"app_id": "a"}}', '{"cn/production": 3}'))
def test_none_when_the_file_is_broken(ask, tmp_path, monkeypatch, text):
    path = tmp_path / "app.json"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("MRELAY_TRIPO_APP", str(path))
    assert ask("cn", "production") is None


def test_read_from_the_file(ask, tmp_path, monkeypatch):
    path = tmp_path / "app.json"
    one = {
        "app_id": "a",
        "hmac_secret": "b",
        "kid": "v1",
        "aes_key_b64": base64.b64encode(bytes(32)).decode(),
    }
    path.write_text(json.dumps({"cn/production": one}), encoding="utf-8")
    monkeypatch.setenv("MRELAY_TRIPO_APP", str(path))
    found = ask("cn", "production")
    assert (found.app_id, found.hmac_secret, found.kid, found.aes_key) == ("a", "b", "v1", bytes(32))
    assert ask("cn", "staging") is None
