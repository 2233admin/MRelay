import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from mrelay.agent import acp_client, mcp_client
from mrelay.core import egress, procenv

EXE = Path(sys.executable)

MCP_SERVER = r"""
import json, sys
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    if m["method"] == "initialize":
        r = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
    elif m["method"] == "tools/list":
        r = {"tools": [{"name": "echo"}, {"name": "big"}]}
    elif m["method"] == "tools/call" and m["params"]["name"] == "big":
        r = {"content": [{"type": "text", "text": "x" * 20000}]}
    elif m["method"] == "tools/call":
        r = {"content": [{"type": "text", "text": json.dumps(m["params"]["arguments"])}]}
    else:
        r = {}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"""


def policy(tmp_path, programs=frozenset({EXE})):
    return procenv.Policy(programs=programs, log_path=tmp_path / "procs.jsonl")


def test_parse_servers_skips_disabled():
    data = {"mcpServers": {"a": {"command": "/x", "args": ["-v"]}, "b": {"command": "/y", "disabled": True}}}
    assert list(mcp_client.parse_servers(data)) == ["a"]
    with pytest.raises(ValueError):
        mcp_client.parse_servers({"mcpServers": {"a": {"command": "/x", "args": [1]}}})


def test_mcp_stdio_round_trip(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(MCP_SERVER, encoding="utf-8")
    spec = mcp_client.ServerSpec("fake", str(EXE), ("-I", str(script)))
    client = mcp_client.StdioClient(policy(tmp_path), spec)
    client.start(timeout=30)
    try:
        assert [t["name"] for t in client.tools] == ["echo", "big"]
        result = client.call_tool("echo", {"q": 1}, timeout=30)
        assert json.loads(result.text) == {"q": 1} and not result.is_error
        with pytest.raises(mcp_client.MCPError, match="unknown tool"):
            client.call_tool("missing", {})
        assert len(client.call_tool("big", {}, timeout=30).text) == mcp_client.MAX_TEXT
    finally:
        client.stop()


def test_mcp_unregistered_program_is_denied(tmp_path):
    spec = mcp_client.ServerSpec("nope", str(EXE), ("-I", "-c", "pass"))
    client = mcp_client.StdioClient(policy(tmp_path, frozenset()), spec)
    with pytest.raises(procenv.ProcessDenied, match="not registered"):
        client.start(timeout=5)


class _Ollama(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self._send({"data": [{"id": "local-q4"}]})

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        self._send({"choices": [{"message": {"content": "收到：" + body["messages"][-1]["content"]}}]})

    def _send(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def local_model():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Ollama)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def test_local_agent_calls_model_through_egress(tmp_path, local_model):
    pol = egress.Policy(loopback_ports=frozenset({local_model}), log_path=tmp_path / "egress.jsonl")
    agent = acp_client.LocalModelAgent(pol, local_model)
    conn = acp_client.ACPConnection.local(agent)
    info = conn.initialize(timeout=10)
    assert info["agentInfo"]["name"] == "MRelay"
    session = conn.request("session/new", {"cwd": str(tmp_path), "mcpServers": []}, timeout=10)["sessionId"]
    seen = []
    result = conn.request(
        "session/prompt",
        {"sessionId": session, "prompt": [{"type": "text", "text": "你好"}]},
        handle=lambda method, params: seen.append(params["update"]["content"]["text"]),
        timeout=10,
    )
    assert result["stopReason"] == "end_turn"
    assert seen == ["收到：当前问题：你好"]
    assert "127.0.0.1" in (tmp_path / "egress.jsonl").read_text()
    conn.close(session)


def test_local_agent_refuses_unregistered_port(tmp_path, local_model):
    pol = egress.Policy(loopback_ports=frozenset(), log_path=tmp_path / "egress.jsonl")
    agent = acp_client.LocalModelAgent(pol, local_model)
    conn = acp_client.ACPConnection.local(agent)
    conn.initialize(timeout=10)
    with pytest.raises(acp_client.ACPError, match="not registered"):
        conn.request("session/new", {}, timeout=10)
        conn.request("session/prompt", {"sessionId": agent._session, "prompt": []}, timeout=10)
