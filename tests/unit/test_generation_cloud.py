import json

import pytest

from mrelay.core import audit, egress
from mrelay.generation import cloud, logic

KEY = "tsk_SECRET_TEST_VALUE_123"
PNG = b"\x89PNG\r\n\x1a\n" + b"pixels" * 4
GLB = b"glTF" + (2).to_bytes(4, "little") + (20).to_bytes(4, "little") + b"\0" * 8


class _Resp:
    def __init__(self, status, data):
        self.status, self._buf = status, data

    def read(self, n):
        chunk, self._buf = self._buf[:n], self._buf[n:]
        return chunk

    def getheaders(self):
        return []


class FakeTripo:
    """Stands in for the socket layer: records each request and replays canned answers."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, target, timeout):
        outer = self

        class Conn:
            def request(self, method, path, body, headers):
                outer.calls.append((method, path, body, dict(headers)))

            def getresponse(self):
                status, data = outer.answers.pop(0)
                return _Resp(status, data)

            def close(self):
                pass

        return Conn()


def answer(data):
    return 200, json.dumps({"code": 0, "data": data}).encode()


def policy(tmp_path, *, hosts=("openapi.tripo3d.ai",)):
    return egress.Policy(
        remote_hosts=frozenset(hosts), online_access=lambda: True, log_path=tmp_path / "egress.jsonl"
    )


def test_text3d_sends_only_with_matching_consent(tmp_path):
    p = policy(tmp_path)
    preview, _ = cloud.build("global", "text3d", prompt="a chair")
    assert preview.as_dict()["sha256"] == preview.consent.body_sha256
    tripo = FakeTripo(answer({"task_id": "t-1"}))
    task = cloud.send(
        p, "global", "text3d", prompt="a chair", consent=preview.consent, api_key=KEY, connect=tripo
    )
    assert task == "t-1"
    method, path, _, headers = tripo.calls[0]
    assert (method, path) == ("POST", "/v3/generation/text-to-model")
    assert headers["Authorization"] == "Bearer " + KEY


def test_send_without_consent_is_denied(tmp_path):
    tripo = FakeTripo()
    with pytest.raises(egress.EgressDenied, match="confirmed preview"):
        cloud.send(
            policy(tmp_path), "global", "text3d", prompt="a chair", consent=None, api_key=KEY, connect=tripo
        )
    assert tripo.calls == []


def test_send_with_mismatched_consent_is_denied(tmp_path):
    tripo = FakeTripo()
    wrong = egress.Consent("POST", "openapi.tripo3d.ai", "/v3/generation/text-to-model", "0" * 64)
    with pytest.raises(egress.EgressDenied, match="confirmed preview"):
        cloud.send(
            policy(tmp_path), "global", "text3d", prompt="a chair", consent=wrong, api_key=KEY, connect=tripo
        )
    assert tripo.calls == []


def test_host_not_allowlisted_is_denied(tmp_path):
    preview, _ = cloud.build("global", "text3d", prompt="a chair")
    tripo = FakeTripo()
    with pytest.raises(egress.EgressDenied, match="allowlist"):
        cloud.send(
            policy(tmp_path, hosts=()),
            "global",
            "text3d",
            prompt="a chair",
            consent=preview.consent,
            api_key=KEY,
            connect=tripo,
        )
    assert tripo.calls == []


def test_image3d_two_step_upload(tmp_path):
    source = tmp_path / "in.png"
    source.write_bytes(PNG)
    p = policy(tmp_path)
    preview, _ = cloud.build("global", "image3d", source=source)
    assert preview.files == (("in.png", len(PNG)),)
    tripo = FakeTripo(answer({"file_token": "tok-9"}), answer({"task_id": "t-2"}))
    task = cloud.send(
        p, "global", "image3d", source=source, consent=preview.consent, api_key=KEY, connect=tripo
    )
    assert task == "t-2"
    assert tripo.calls[0][1] == "/v3/files"
    assert b'"input": "tok-9"' in tripo.calls[1][2]


def test_image3d_changed_file_is_denied(tmp_path):
    source = tmp_path / "in.png"
    source.write_bytes(PNG)
    preview, _ = cloud.build("global", "image3d", source=source)
    source.write_bytes(PNG + b"edited")
    tripo = FakeTripo()
    with pytest.raises(egress.EgressDenied, match="confirmed preview"):
        cloud.send(
            policy(tmp_path),
            "global",
            "image3d",
            source=source,
            consent=preview.consent,
            api_key=KEY,
            connect=tripo,
        )
    assert tripo.calls == []


def test_poll_and_download(tmp_path):
    p = policy(tmp_path, hosts=("openapi.tripo3d.ai", "cdn.example.com"))
    tripo = FakeTripo(
        answer({"status": "running"}),
        answer({"status": "success", "output": {"model_url": "https://cdn.example.com/m.glb"}}),
        (200, GLB),
    )
    assert cloud.poll(p, "global", "t-1", api_key=KEY, connect=tripo) is None
    url = cloud.poll(p, "global", "t-1", api_key=KEY, connect=tripo)
    assert url == "https://cdn.example.com/m.glb"
    assert cloud.download(p, url, connect=tripo) == GLB


def test_download_rejects_non_glb(tmp_path):
    p = policy(tmp_path, hosts=("cdn.example.com",))
    tripo = FakeTripo((200, b"<html>"))
    with pytest.raises(cloud.CloudError, match="GLB"):
        cloud.download(p, "https://cdn.example.com/m.glb", connect=tripo)


def test_failed_task_raises(tmp_path):
    tripo = FakeTripo(answer({"status": "failed"}))
    with pytest.raises(cloud.CloudError, match="终止"):
        cloud.poll(policy(tmp_path), "global", "t-1", api_key=KEY, connect=tripo)


def test_key_never_reaches_egress_log(tmp_path):
    p = policy(tmp_path)
    preview, _ = cloud.build("global", "text3d", prompt="a chair")
    cloud.send(
        p,
        "global",
        "text3d",
        prompt="a chair",
        consent=preview.consent,
        api_key=KEY,
        connect=FakeTripo(answer({"task_id": "t-3"})),
    )
    with pytest.raises(egress.EgressDenied):
        cloud.send(p, "global", "text3d", prompt="a chair", consent=None, api_key=KEY, connect=FakeTripo())
    assert KEY not in p.log_path.read_text(encoding="utf-8")
    decisions = [r["decision"] for r in audit.read(p.log_path)]
    assert "allowed" in decisions and decisions[-1] == "denied"


def test_bad_key_is_refused_without_echo(tmp_path):
    with pytest.raises(cloud.CloudError) as info:
        cloud.send(
            policy(tmp_path),
            "global",
            "text3d",
            prompt="a",
            consent=None,
            api_key="bad\nkey",
            connect=FakeTripo(),
        )
    assert "bad" not in str(info.value)


def test_download_host_not_allowlisted_names_the_host(tmp_path):
    p = policy(tmp_path, hosts=("openapi.tripo3d.ai",))
    with pytest.raises(cloud.CloudError, match=r"cdn\.example\.com"):
        cloud.download(p, "https://cdn.example.com/m.glb", connect=FakeTripo())


def test_preview_lists_fixed_options(tmp_path):
    preview, _ = cloud.build("global", "text3d", prompt="a chair")
    assert preview.as_dict()["options"] == {"model": logic.TRIPO_MODEL}


def test_multiview_previews_each_upload_and_sends_under_its_consent(tmp_path):
    views = []
    for i in range(2):
        view = tmp_path / f"v{i}.png"
        view.write_bytes(PNG + bytes([i]))
        views.append(view)
    preview, _ = cloud.build("global", "multiview", sources=views)
    assert len(preview.more) == 1 and [n for n, _ in preview.files] == ["v0.png", "v1.png"]
    p = policy(tmp_path)
    tripo = FakeTripo(
        answer({"file_token": "tok-a"}),
        answer({"file_token": "tok-b"}),
        answer({"task_id": "mv-1"}),
    )
    task = cloud.send(
        p,
        "global",
        "multiview",
        consent=preview.consent,
        api_key=KEY,
        connect=tripo,
        sources=views,
        more=preview.more,
    )
    assert task == "mv-1"
    assert [c[1] for c in tripo.calls] == ["/v3/files", "/v3/files", "/v3/generation/multiview-to-model"]
    created = json.loads(tripo.calls[2][2])
    assert created["inputs"][:2] == [{"file_token": "tok-a"}, {"file_token": "tok-b"}]


def test_multiview_needs_consent_for_every_view(tmp_path):
    views = []
    for i in range(2):
        view = tmp_path / f"v{i}.png"
        view.write_bytes(PNG + bytes([i]))
        views.append(view)
    preview, _ = cloud.build("global", "multiview", sources=views)
    tripo = FakeTripo()
    with pytest.raises(cloud.CloudError, match="确认"):
        cloud.send(
            policy(tmp_path),
            "global",
            "multiview",
            consent=preview.consent,
            api_key=KEY,
            connect=tripo,
            sources=views,
            more=(),
        )
    assert tripo.calls == []
    with pytest.raises(cloud.CloudError, match="2 至 4"):
        cloud.build("global", "multiview", sources=views[:1])
