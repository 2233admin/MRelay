import json
import threading

import pytest

from mrelay.core import egress
from mrelay.generation import llm


class Resp:
    def __init__(self, chunks, status=200):
        self.status = status
        self._chunks = list(chunks)
        self.reads = 0

    def read1(self, n):
        self.reads += 1
        return self._chunks.pop(0) if self._chunks else b""

    def getheaders(self):
        return []


class Conn:
    def __init__(self, resp, spy):
        self.resp, self.spy = resp, spy
        self.closed = False

    def request(self, method, path, body, headers):
        self.spy.append((method, path, headers))

    def getresponse(self):
        return self.resp

    def close(self):
        self.closed = True


def _connector(chunks, status=200):
    made = {"calls": [], "conns": []}

    def connect(target, timeout):
        resp = Resp(chunks, status)
        conn = Conn(resp, made["calls"])
        made["conns"].append(conn)
        return conn

    return connect, made


def _policy(
    tmp_path,
    *,
    hosts=frozenset({"api.example.com"}),
    standing=frozenset({("api.example.com", "llm.chat")}),
    cap=None,
):
    return egress.Policy(
        remote_hosts=hosts,
        online_access=lambda: True,
        standing=standing,
        log_path=tmp_path / "egress.jsonl",
    )


def _sse(*deltas):
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': d}}]})}\n\n" for d in deltas]
    return [line.encode() for line in lines] + [b"data: [DONE]\n\n"]


def test_denied_host_never_connects(tmp_path):
    connect, made = _connector(_sse("x"))
    policy = _policy(tmp_path, standing=frozenset())
    with pytest.raises(egress.EgressDenied):
        egress.stream(
            policy, "POST", "https://api.example.com/v1", feature="llm.chat", body=b"{}", connect=connect
        )
    assert made["conns"] == []


def test_chunks_arrive_in_order_and_the_total_is_logged(tmp_path):
    chunks = [b"alpha", b"beta", b"gamma"]
    connect, made = _connector(chunks)
    got = list(
        egress.stream(_policy(tmp_path), "GET", "https://api.example.com/x", feature="t", connect=connect)
    )
    assert got == chunks
    assert made["conns"][0].closed
    record = json.loads((tmp_path / "egress.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert record["bytes_in"] == sum(map(len, chunks)) and record["cancelled"] is False


def test_cancel_stops_reading_and_closes_the_connection(tmp_path):
    connect, made = _connector([b"1", b"2", b"3", b"4"])
    cancel = threading.Event()
    seen = []
    for chunk in egress.stream(
        _policy(tmp_path), "GET", "https://api.example.com/x", feature="t", cancel=cancel, connect=connect
    ):
        seen.append(chunk)
        cancel.set()
    assert seen == [b"1"]
    assert made["conns"][0].closed
    assert made["conns"][0].resp.reads == 1
    record = json.loads((tmp_path / "egress.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert record["cancelled"] is True


def test_closing_the_generator_closes_the_connection(tmp_path):
    connect, made = _connector([b"a", b"b"])
    gen = egress.stream(_policy(tmp_path), "GET", "https://api.example.com/x", feature="t", connect=connect)
    assert next(gen) == b"a"
    gen.close()
    assert made["conns"][0].closed


def test_oversize_cap_is_still_enforced(tmp_path):
    connect, made = _connector([b"x" * 6, b"y" * 6])
    gen = egress.stream(
        _policy(tmp_path), "GET", "https://api.example.com/x", feature="t", max_bytes=10, connect=connect
    )
    got = []
    with pytest.raises(egress.EgressDenied, match="exceeds"):
        for chunk in gen:
            got.append(chunk)
    assert got == [b"x" * 6]
    assert made["conns"][0].closed


def test_non_200_is_a_stream_failure(tmp_path):
    connect, _ = _connector([b"nope"], status=503)
    with pytest.raises(egress.StreamFailed) as info:
        list(
            egress.stream(_policy(tmp_path), "GET", "https://api.example.com/x", feature="t", connect=connect)
        )
    assert info.value.status == 503


def test_parse_sse_handles_split_lines_and_done():
    body = (
        b'data: {"choices":[{"delta":{"content":"He"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
    )
    pieces = [body[:30], body[30:70], body[70:]]
    assert list(llm.parse_sse(pieces)) == ["He", "llo"]
    assert (
        list(llm.parse_sse([b'data: {"choices":[{"delta":{}}]}\n', b"data: [DONE]\n", b"data: ignored\n"]))
        == []
    )


def test_parse_sse_rejects_malformed_events():
    with pytest.raises(llm.ServiceError):
        list(llm.parse_sse([b"data: {not json}\n"]))


def test_remote_stream_yields_deltas_in_order_and_sends_stream_true(tmp_path):
    connect, made = _connector(_sse("one ", "two"))
    gen = llm.remote_chat_stream(
        _policy(tmp_path),
        "https://api.example.com/v1",
        "sk-TEST-KEY",
        model="m",
        system="s",
        user="u",
        connect=connect,
    )
    assert list(gen) == ["one ", "two"]
    method, path, headers = made["calls"][0]
    assert method == "POST" and path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-TEST-KEY"
    assert b"sk-TEST-KEY" not in (tmp_path / "egress.jsonl").read_bytes()


def test_remote_stream_without_standing_never_connects(tmp_path):
    connect, made = _connector(_sse("x"))
    with pytest.raises(egress.EgressDenied):
        llm.remote_chat_stream(
            _policy(tmp_path, standing=frozenset()),
            "https://api.example.com/v1",
            "sk-TEST-KEY",
            model="m",
            system="s",
            user="u",
            connect=connect,
        )
    assert made["conns"] == []


def test_remote_stream_cancel_mid_reply(tmp_path):
    connect, made = _connector(_sse("a", "b", "c"))
    cancel = threading.Event()
    got = []
    gen = llm.remote_chat_stream(
        _policy(tmp_path),
        "https://api.example.com/v1",
        "sk-TEST-KEY",
        model="m",
        system="s",
        user="u",
        cancel=cancel,
        connect=connect,
    )
    for delta in gen:
        got.append(delta)
        cancel.set()
    assert got == ["a"]
    assert made["conns"][0].closed


def test_local_stream_through_the_fake_server(tmp_path, fake):
    body = b"".join(_sse("hi ", "there"))
    fake.routes[("POST", "/v1/chat/completions")] = (200, body)
    policy = egress.Policy(loopback_ports=frozenset({fake.server_address[1]}), log_path=tmp_path / "e.jsonl")
    got = list(llm.chat_stream(policy, fake.server_address[1], model="m", system="s", user="u"))
    assert got == ["hi ", "there"]
