import json

import pytest

from mrelay.agent import mcp_http
from mrelay.agent.mcp_client import MCPError, ProtocolMethods, ToolResult
from mrelay.core import egress


class Protocol(ProtocolMethods):
    """Canned replies per method; exercises the shared resource and prompt code without a process."""

    name = "canned"

    def __init__(self, answers):
        self.answers = answers
        self.sent = []
        self.tools = [{"name": "echo"}]

    def request(self, method, params, *, timeout=60.0):
        self.sent.append((method, dict(params)))
        return self.answers[method]


def _server_route(body: bytes):
    message = json.loads(body)
    if "id" not in message:
        return 202, b""
    method = message["method"]
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}, "resources": {}}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo"}]}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": "echo:" + message["params"]["arguments"]["text"]}]}
    elif method == "resources/list":
        result = {"resources": [{"uri": "mem://a", "name": "a", "mimeType": "text/plain"}]}
    elif method == "resources/read":
        result = {"contents": [{"uri": "mem://a", "text": "hello"}, {"uri": "mem://b", "blob": "AAAA"}]}
    else:
        return 200, json.dumps(
            {"jsonrpc": "2.0", "id": message["id"], "error": {"message": "no such"}}
        ).encode()
    return 200, json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}).encode()


def test_http_client_refuses_remote_servers(tmp_path):
    policy = egress.Policy(log_path=tmp_path / "e.jsonl")
    with pytest.raises(MCPError, match="loopback"):
        mcp_http.HttpClient(policy, "https://mcp.example.com/mcp", name="remote")


def test_http_client_round_trip_through_egress(tmp_path, fake):
    fake.routes[("POST", "/mcp")] = _server_route
    port = fake.server_address[1]
    policy = egress.Policy(loopback_ports=frozenset({port}), log_path=tmp_path / "e.jsonl")
    client = mcp_http.HttpClient(policy, f"http://127.0.0.1:{port}/mcp", name="local")
    client.start(timeout=5)
    assert client.tools == [{"name": "echo"}]
    assert client.call_tool("echo", {"text": "hi"}).text == "echo:hi"
    assert client.list_resources() == [{"uri": "mem://a", "name": "a", "mimeType": "text/plain"}]
    read = client.read_resource("mem://a")
    assert "hello" in read.text and "二进制内容 4 字符" in read.text
    audit = (tmp_path / "e.jsonl").read_text(encoding="utf-8")
    assert "mcp.http" in audit and "hi" not in audit


def test_http_client_rejects_unregistered_port(tmp_path, fake):
    port = fake.server_address[1]
    policy = egress.Policy(loopback_ports=frozenset(), log_path=tmp_path / "e.jsonl")
    client = mcp_http.HttpClient(policy, f"http://127.0.0.1:{port}/mcp", name="local")
    with pytest.raises(egress.EgressDenied):
        client.request("ping", {}, timeout=2)


def test_pick_reads_matching_id_from_event_stream():
    body = (
        b'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"x":1}}\n\ndata: {"id":3,"result":{}}\n\n'
    )
    found = mcp_http._pick(body, "text/event-stream; charset=utf-8", 2)
    assert found == {"jsonrpc": "2.0", "id": 2, "result": {"x": 1}}
    assert mcp_http._pick(b"", "application/json", 1) is None


def test_resources_are_bounded_and_text_only_inline():
    client = Protocol(
        {
            "resources/list": {
                "resources": [{"uri": "x" * 3000}, {"uri": "ok://one", "name": "one"}, "junk"]
                + [{"uri": f"u{i}"} for i in range(300)]
            },
            "resources/read": {"contents": [{"uri": "ok", "text": "a" * 9000}, {"blob": "QUJD"}]},
        }
    )
    rows = client.list_resources()
    assert rows[0] == {"uri": "ok://one", "name": "one"}
    assert len(rows) <= 200 and all(len(r["uri"]) <= 2048 for r in rows)
    assert len(client.read_resource("ok").text) <= 8000
    client.answers["resources/read"] = {"contents": [{"blob": "QUJD"}]}
    assert client.read_resource("ok").text == "[二进制内容 4 字符，未内联]"


def test_read_resource_refuses_empty_or_huge_uri():
    client = Protocol({})
    with pytest.raises(MCPError):
        client.read_resource("")
    with pytest.raises(MCPError):
        client.read_resource("u" * 3000)


def test_prompts_list_names_and_render_messages():
    client = Protocol(
        {
            "prompts/list": {
                "prompts": [
                    {"name": "greet", "description": "say hi", "arguments": [{"name": "who"}, {"bad": 1}]},
                    {"description": "no name"},
                ]
            },
            "prompts/get": {
                "messages": [
                    {"role": "user", "content": {"type": "text", "text": "hi Ann"}},
                    {"role": "assistant", "content": {"type": "image", "data": "x"}},
                ]
            },
        }
    )
    assert client.list_prompts() == [{"name": "greet", "description": "say hi", "arguments": ["who"]}]
    rendered = client.get_prompt("greet", {"who": "Ann"})
    assert isinstance(rendered, ToolResult) and rendered.text == "user: hi Ann"
    assert client.sent[-1] == ("prompts/get", {"name": "greet", "arguments": {"who": "Ann"}})
