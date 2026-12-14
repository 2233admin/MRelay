import http.server
import threading

import pytest

from mrelay.core import audit, egress


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"echo:" + body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def policy(tmp_path, **kw):
    return egress.Policy(log_path=tmp_path / "egress.jsonl", **kw)


def test_registered_loopback_port_is_allowed_and_logged(tmp_path, server):
    p = policy(tmp_path, loopback_ports=frozenset({server}))
    r = egress.request(
        p,
        "post",
        f"http://localhost:{server}/run?key=secret",
        feature="t",
        body=b"hi",
        headers={"Authorization": "Bearer secret"},
    )
    assert (r.status, r.body) == (200, b"echo:hi")
    log = audit.read(p.log_path)[-1]
    assert log["decision"] == "allowed" and log["host"] == "127.0.0.1" and log["path"] == "/run"
    assert "secret" not in p.log_path.read_text()


@pytest.mark.parametrize(
    "url, reason",
    [
        ("http://127.0.0.1:9999/", "not registered"),
        ("ftp://127.0.0.1/", "scheme"),
        ("http://user:pw@127.0.0.1:9999/", "credentials"),
        ("https://example.com/", "online access"),
    ],
)
def test_denied(tmp_path, url, reason):
    p = policy(tmp_path)
    with pytest.raises(egress.EgressDenied, match=reason):
        egress.request(p, "GET", url, feature="t")
    assert audit.read(p.log_path)[-1]["decision"] == "denied"


def remote(tmp_path):
    return policy(tmp_path, remote_hosts=frozenset({"api.example.com"}), online_access=lambda: True)


def test_remote_rules(tmp_path):
    p = remote(tmp_path)
    for url, reason in [
        ("https://other.com/", "allowlist"),
        ("http://api.example.com/", "https"),
        ("https://api.example.com/x", "confirmed preview"),
    ]:
        with pytest.raises(egress.EgressDenied, match=reason):
            egress.request(p, "POST", url, feature="t", body=b"a")


def test_remote_get_needs_no_consent_but_still_policy(tmp_path):
    seen = []

    class Fake:
        def request(self, method, path, body, headers):
            seen.append((method, path, body))

        def getresponse(self):
            class R:
                status = 200

                def __init__(self):
                    self._data = [b"x", b""]

                def read(self, n):
                    return self._data.pop(0)

                def getheaders(self):
                    return []

            return R()

        def close(self):
            pass

    p = remote(tmp_path)
    r = egress.request(p, "GET", "https://api.example.com/t/1", feature="t", connect=lambda t, s: Fake())
    assert r.status == 200 and seen == [("GET", "/t/1", None)]
    with pytest.raises(egress.EgressDenied, match="confirmed preview"):
        egress.request(p, "GET", "https://api.example.com/t/1", feature="t", body=b"smuggled")
    with pytest.raises(egress.EgressDenied, match="allowlist"):
        egress.request(p, "GET", "https://other.com/", feature="t")


def test_consent_is_bound_to_body(tmp_path):
    p = remote(tmp_path)
    url = "https://api.example.com/upload"
    consent = egress.preview("POST", url, b"approved")
    with pytest.raises(egress.EgressDenied, match="confirmed preview"):
        egress.request(p, "POST", url, feature="t", body=b"tampered", consent=consent)

    sent = {}

    class Fake:
        def request(self, method, path, body, headers):
            sent.update(method=method, path=path, body=body)

        def getresponse(self):
            class R:
                status = 201

                def __init__(self):
                    self._data = [b"ok", b""]

                def read(self, n):
                    return self._data.pop(0)

                def getheaders(self):
                    return []

            return R()

        def close(self):
            pass

    r = egress.request(
        p, "POST", url, feature="t", body=b"approved", consent=consent, connect=lambda target, timeout: Fake()
    )
    assert r.status == 201 and sent["body"] == b"approved"


def test_response_size_limit(tmp_path, server):
    p = policy(tmp_path, loopback_ports=frozenset({server}))
    with pytest.raises(egress.EgressDenied, match="exceeds"):
        egress.request(p, "POST", f"http://127.0.0.1:{server}/", feature="t", body=b"x" * 64, max_bytes=8)


def standing_policy(tmp_path, *, online=True, standing=frozenset({("api.example.com", "llm.chat")})):
    return policy(
        tmp_path,
        remote_hosts=frozenset({"api.example.com"}),
        online_access=lambda: online,
        standing=standing,
    )


def fake_connect(sent):
    class Fake:
        def request(self, method, path, body, headers):
            sent.append((method, path, body, headers))

        def getresponse(self):
            class R:
                status = 200

                def __init__(self):
                    self._data = [b"ok", b""]

                def read(self, n):
                    return self._data.pop(0)

                def getheaders(self):
                    return []

            return R()

        def close(self):
            pass

    return lambda target, timeout: Fake()


def test_standing_allows_only_that_feature_and_host(tmp_path):
    sent = []
    p = standing_policy(tmp_path)
    url = "https://api.example.com/v1/chat/completions"
    r = egress.request(p, "POST", url, feature="llm.chat", body=b"hi", connect=fake_connect(sent))
    assert r.status == 200 and sent[0][2] == b"hi"
    assert audit.read(p.log_path)[-1] == {
        **audit.read(p.log_path)[-1],
        "feature": "llm.chat",
        "bytes_out": 2,
        "decision": "allowed",
    }
    with pytest.raises(egress.EgressDenied, match="confirmed preview"):
        egress.request(p, "POST", url, feature="cloud.tripo", body=b"hi")
    other = standing_policy(tmp_path, standing=frozenset({("elsewhere.example.com", "llm.chat")}))
    with pytest.raises(egress.EgressDenied, match="allowlist"):
        egress.request(other, "POST", "https://other.example.com/x", feature="llm.chat", body=b"hi")


def test_standing_does_not_bypass_other_rules(tmp_path):
    off = standing_policy(tmp_path, online=False)
    with pytest.raises(egress.EgressDenied, match="online access"):
        egress.request(off, "POST", "https://api.example.com/x", feature="llm.chat", body=b"hi")
    p = standing_policy(tmp_path)
    with pytest.raises(egress.EgressDenied, match="https"):
        egress.request(p, "POST", "http://api.example.com/x", feature="llm.chat", body=b"hi")
    with pytest.raises(egress.EgressDenied, match="not registered"):
        egress.request(p, "POST", "http://127.0.0.1:9/x", feature="llm.chat", body=b"hi")


def test_standing_never_applies_to_bodyless_or_get_with_body(tmp_path):
    p = standing_policy(tmp_path)
    with pytest.raises(egress.EgressDenied, match="confirmed preview"):
        egress.request(p, "GET", "https://api.example.com/x", feature="llm.chat", body=b"smuggled")
    sent = []
    egress.request(p, "GET", "https://api.example.com/x", feature="llm.chat", connect=fake_connect(sent))
    assert sent[0][0] == "GET"
