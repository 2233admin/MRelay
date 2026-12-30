import base64
import http.client
import json
import socket
import stat
import sys
import time

import pytest

from mrelay.core import audit
from mrelay.core.ingress import MAX_BODY, Gateway, Ingress, RpcError, Scope
from mrelay.core.ops import Operation, Param, Registry, Result

PNG = b"\x89PNG\r\n\x1a\n" + b"fake-image-bytes"


def _registry():
    reg = Registry()

    def echo(ctx, v):
        return Result(True, "echoed", {"said": v["text"]})

    def render(ctx, v):
        target = ctx["root"] / ".mrelay" / "renders" / "p.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(PNG)
        return Result(True, "rendered", {"path": ".mrelay/renders/p.png"})

    reg.add(
        Operation(
            id="test.echo",
            label="e",
            description="echo text",
            params=(Param("text", "str", "t", required=True),),
            run=echo,
            effect="readonly",
        )
    )
    reg.add(
        Operation(
            id="observe.render",
            label="r",
            description="render",
            params=(Param("size", "int", "s", default=256, min=128, max=1024),),
            run=render,
            undo=False,
            effect="writes_files",
        )
    )
    reg.add(
        Operation(
            id="test.look",
            label="p",
            description="look at a picture",
            params=(Param("path", "str", "p", required=True),),
            run=lambda ctx, v: Result(True, "look", {"picture": v["path"]}),
            effect="readonly",
        )
    )
    reg.add(
        Operation(
            id="test.hidden",
            label="h",
            description="not for agents",
            run=echo,
            agent=False,
        )
    )
    return reg


def _gateway(root, reg=None, executor=None, skills=None):
    reg = reg or _registry()
    ctx = {"root": root}
    return Gateway(
        registry=reg,
        root=root,
        scope=lambda: Scope(ctx, "自动执行", False),
        executor=executor or (lambda fn: fn()),
        skills_root=skills,
    )


@pytest.fixture
def skills(tmp_path):
    root = tmp_path / "skills"
    (root / "alpha" / "references").mkdir(parents=True)
    (root / "alpha" / "SKILL.md").write_text("# alpha\nbody", encoding="utf-8")
    (root / "alpha" / "references" / "ref.md").write_text("ref text", encoding="utf-8")
    (root / "loose").mkdir()
    (root / "loose" / "notes.md").write_text("no SKILL.md here", encoding="utf-8")
    (tmp_path / "secret.md").write_text("outside", encoding="utf-8")
    return root


@pytest.fixture
def server(tmp_path, skills):
    project = tmp_path / "proj"
    project.mkdir()
    ingress = Ingress(_gateway(project, skills=skills))
    ingress.start(0)
    yield ingress
    ingress.stop()


def send(ingress, body=None, *, token=None, host=None, origin=None, method="POST", path="/mcp", length=None):
    conn = http.client.HTTPConnection("127.0.0.1", ingress.port, timeout=10)
    headers = {"Host": host or f"127.0.0.1:{ingress.port}"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if origin is not None:
        headers["Origin"] = origin
    payload = b""
    if body is not None:
        payload = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if length is not None:
        headers["Content-Length"] = str(length)
    elif method == "POST":
        headers["Content-Length"] = str(len(payload))
    try:
        conn.request(method, path, body=payload or None, headers=headers)
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), resp.read()
    finally:
        conn.close()


def auth(ingress):
    return ingress.gateway.token


def rpc(ingress, method, params=None, msg_id=1):
    message = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        message["params"] = params
    status, _, body = send(ingress, message, token=auth(ingress))
    assert status == 200
    return json.loads(body)


def test_descriptor_written_and_removed(tmp_path, skills):
    project = tmp_path / "p"
    project.mkdir()
    ingress = Ingress(_gateway(project, skills=skills))
    url = ingress.start(0)
    descriptor = project / ".mrelay" / "mcp.json"
    data = json.loads(descriptor.read_text(encoding="utf-8"))
    assert data == {"url": url, "token": ingress.gateway.token}
    assert len(data["token"]) == 64
    assert url.startswith("http://127.0.0.1:") and url.endswith("/mcp")
    if sys.platform != "win32":
        assert stat.S_IMODE(descriptor.stat().st_mode) == 0o600
    ingress.stop()
    assert not descriptor.exists()
    assert not ingress.running


def test_start_twice_and_bad_port_are_refused(tmp_path):
    ingress = Ingress(_gateway(tmp_path))
    ingress.start(0)
    try:
        with pytest.raises(RuntimeError):
            ingress.start(0)
    finally:
        ingress.stop()
    with pytest.raises(ValueError):
        Ingress(_gateway(tmp_path)).start(70000)


def test_missing_or_wrong_token_is_401(server):
    body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    assert send(server, body)[0] == 401
    assert send(server, body, token="0" * 64)[0] == 401
    assert send(server, body, token=auth(server)[:-1])[0] == 401


def test_wrong_scheme_is_401(server):
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    payload = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
    conn.request(
        "POST",
        "/mcp",
        body=payload,
        headers={
            "Host": f"127.0.0.1:{server.port}",
            "Authorization": f"Basic {auth(server)}",
            "Content-Length": str(len(payload)),
        },
    )
    assert conn.getresponse().status == 401
    conn.close()


@pytest.mark.parametrize("host", ["evil.example:PORT", "127.0.0.1", "127.0.0.1:1", "[::1]:PORT"])
def test_bad_host_is_403(server, host):
    body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    status, _, _ = send(server, body, token=auth(server), host=host.replace("PORT", str(server.port)))
    assert status == 403


def test_localhost_host_is_accepted(server):
    body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    status, _, raw = send(server, body, token=auth(server), host=f"localhost:{server.port}")
    assert status == 200 and json.loads(raw)["result"] == {}


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://127.0.0.1:PORT"])
def test_foreign_origin_is_403(server, origin):
    body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    status, _, _ = send(server, body, token=auth(server), origin=origin.replace("PORT", str(server.port)))
    assert status == 403


def test_refusal_reaches_a_client_that_is_still_sending(server):
    head = (
        f"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{server.port}\r\nOrigin: null\r\nContent-Length: 20\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", server.port), timeout=10) as client:
        client.sendall(head.encode())
        for _ in range(2):
            time.sleep(0.1)
            client.sendall(b"x" * 10)
        time.sleep(0.1)
        assert client.recv(64).startswith(b"HTTP/1.0 403")


def test_no_origin_header_is_fine(server):
    status, _, _ = send(server, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, token=auth(server))
    assert status == 200


def test_oversized_body_is_413_without_reading(server):
    status, _, _ = send(server, token=auth(server), length=MAX_BODY + 1)
    assert status == 413


def test_body_at_cap_is_still_parsed(tmp_path):
    padding = "x" * (MAX_BODY - 200)
    gateway = _gateway(tmp_path)
    message = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"p": padding}})
    assert len(message.encode()) <= MAX_BODY
    gateway.arm("t" * 64, 1)
    reply = gateway.handle(
        "POST",
        "/mcp",
        {"Host": "127.0.0.1:1", "Authorization": "Bearer " + "t" * 64, "Content-Length": str(len(message))},
        lambda n: message.encode()[:n],
    )
    assert reply.status == 200


def test_wrong_method_and_path(server):
    assert send(server, None, token=auth(server), method="GET")[0] == 405
    assert (
        send(server, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, token=auth(server), path="/other")[0]
        == 404
    )


def test_notification_and_client_response_get_202(server):
    status, _, body = send(
        server, {"jsonrpc": "2.0", "method": "notifications/initialized"}, token=auth(server)
    )
    assert status == 202 and body == b""
    assert send(server, {"jsonrpc": "2.0", "id": 9, "result": {}}, token=auth(server))[0] == 202


def test_initialize_negotiates_known_versions(server):
    out = rpc(server, "initialize", {"protocolVersion": "2026-07-28"})["result"]
    assert out["protocolVersion"] == "2026-07-28"
    assert out["serverInfo"]["name"] == "mrelay"
    assert set(out["capabilities"]) == {"tools", "resources"}
    assert rpc(server, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == (
        "2025-06-18"
    )


def test_tools_list_comes_from_registry_with_effect_notes(server):
    tools = {t["name"]: t for t in rpc(server, "tools/list")["result"]["tools"]}
    assert set(tools) == {"test.echo", "test.look", "observe.render"}
    assert tools["test.echo"]["description"].endswith("（副作用：只读）")
    assert tools["observe.render"]["description"].endswith("（副作用：写文件）")
    assert tools["observe.render"]["inputSchema"]["properties"]["size"]["maximum"] == 1024


def test_tools_call_routes_through_registry(server):
    out = rpc(server, "tools/call", {"name": "test.echo", "arguments": {"text": "hi"}})["result"]
    assert out["isError"] is False
    payload = json.loads(out["content"][0]["text"])
    assert payload == {"ok": True, "message": "echoed", "said": "hi"}


def test_tools_call_bad_arguments_and_unknown_tool_are_errors(server):
    bad = rpc(server, "tools/call", {"name": "test.echo", "arguments": {"text": 3}})["result"]
    assert bad["isError"] is True
    unknown = rpc(server, "tools/call", {"name": "test.hidden", "arguments": {}})["result"]
    assert unknown["isError"] is True and "unknown tool" in unknown["content"][0]["text"]


def test_render_returns_image_content(server):
    out = rpc(server, "tools/call", {"name": "observe.render", "arguments": {"size": 256}})["result"]
    image = out["content"][0]
    assert image["type"] == "image" and image["mimeType"] == "image/png"
    assert base64.b64decode(image["data"]) == PNG
    assert out["content"][1]["type"] == "text"


def test_every_picture_reaches_the_agent_as_an_image(server, tmp_path):
    (server.gateway.root / "seen.png").write_bytes(PNG)
    call = {"name": "test.look", "arguments": {"path": "seen.png"}}
    content = rpc(server, "tools/call", call)["result"]["content"]
    assert content[0]["type"] == "image" and base64.b64decode(content[0]["data"]) == PNG
    call["arguments"]["path"] = "gone.png"  # a lost picture must not lose the answer
    content = rpc(server, "tools/call", call)["result"]["content"]
    assert [c["type"] for c in content] == ["text"]


def test_executor_timeout_is_reported_not_crashed(tmp_path):
    def slow(fn):
        raise TimeoutError

    ingress = Ingress(_gateway(tmp_path, executor=slow))
    ingress.start(0)
    try:
        out = rpc(ingress, "tools/call", {"name": "test.echo", "arguments": {"text": "x"}})["result"]
        assert out["isError"] is True and "超时" in out["content"][0]["text"]
    finally:
        ingress.stop()


def test_executor_crash_is_generic(tmp_path):
    def boom(fn):
        raise RuntimeError("secret detail")

    ingress = Ingress(_gateway(tmp_path, executor=boom))
    ingress.start(0)
    try:
        out = rpc(ingress, "tools/call", {"name": "test.echo", "arguments": {"text": "x"}})["result"]
        assert out["content"][0]["text"] == "内部错误"
    finally:
        ingress.stop()


def test_parse_batch_and_unknown_method(server):
    conn_raw = send(server, b"{not json", token=auth(server))[2]
    assert json.loads(conn_raw)["error"]["code"] == -32700
    batch = send(server, [{"jsonrpc": "2.0", "id": 1, "method": "ping"}], token=auth(server))[2]
    assert json.loads(batch)["error"]["code"] == -32600
    missing = rpc(server, "nope/none")
    assert missing["error"]["code"] == -32601


def test_resources_list_and_read(server):
    listed = rpc(server, "resources/list")["result"]["resources"]
    uris = {r["uri"] for r in listed}
    assert uris == {"skill://alpha/SKILL.md", "skill://alpha/references/ref.md"}
    text = rpc(server, "resources/read", {"uri": "skill://alpha/SKILL.md"})["result"]["contents"][0]["text"]
    assert text.startswith("# alpha")


@pytest.mark.parametrize(
    "uri",
    ["skill://../secret.md", "skill:///etc/passwd", "file:///etc/passwd", "skill://alpha/../../secret.md", 5],
)
def test_resources_read_refuses_escape(server, uri):
    out = rpc(server, "resources/read", {"uri": uri})
    assert "error" in out and out["error"]["code"] == -32602


def test_calls_are_logged_without_token_or_arguments(server):
    rpc(server, "tools/call", {"name": "test.echo", "arguments": {"text": "private-words"}})
    rows = audit.read(server.gateway.log_path)
    call = [r for r in rows if r["method"] == "tools/call"][-1]
    assert call["tool"] == "test.echo" and call["ok"] is True and isinstance(call["ms"], int)
    raw = server.gateway.log_path.read_text(encoding="utf-8")
    assert auth(server) not in raw and "private-words" not in raw


def test_gateway_pure_handle_without_socket(tmp_path):
    gateway = _gateway(tmp_path)
    gateway.arm("a" * 64, 4321)
    body = b'{"jsonrpc":"2.0","id":3,"method":"ping"}'
    headers = {
        "host": "127.0.0.1:4321",
        "authorization": "Bearer " + "a" * 64,
        "content-length": str(len(body)),
    }
    reply = gateway.handle("POST", "/mcp", headers, lambda n: body[:n])
    assert reply.status == 200 and json.loads(reply.body) == {"jsonrpc": "2.0", "id": 3, "result": {}}
    bad = gateway.handle("POST", "/mcp", {**headers, "host": "evil:4321"}, lambda n: body)
    assert bad.status == 403


def test_agent_md_and_project_skills_are_exposed(tmp_path, skills):
    project = tmp_path / "proj"
    (project / ".mrelay" / "skills" / "beta").mkdir(parents=True)
    (project / ".mrelay" / "skills" / "beta" / "SKILL.md").write_text("# beta", encoding="utf-8")
    (project / ".mrelay" / "AGENT.md").write_text("project rules", encoding="utf-8")
    gateway = _gateway(project, skills=skills)
    uris = {r["uri"] for r in gateway.resource_list()}
    assert {"agent://AGENT.md", "skill://beta/SKILL.md", "skill://alpha/SKILL.md"} <= uris
    text = gateway.resource_read("agent://AGENT.md")["text"]
    assert text == "project rules"


def test_project_skill_overrides_bundled_with_same_name(tmp_path, skills):
    project = tmp_path / "proj"
    (project / ".mrelay" / "skills" / "alpha").mkdir(parents=True)
    (project / ".mrelay" / "skills" / "alpha" / "SKILL.md").write_text("# project alpha", encoding="utf-8")
    gateway = _gateway(project, skills=skills)
    assert gateway.resource_read("skill://alpha/SKILL.md")["text"] == "# project alpha"
    assert "skill://alpha/references/ref.md" not in {r["uri"] for r in gateway.resource_list()}


def test_no_agent_md_means_no_resource(tmp_path, skills):
    gateway = _gateway(tmp_path, skills=skills)
    with pytest.raises(RpcError):
        gateway.resource_read("agent://AGENT.md")
    assert "agent://AGENT.md" not in {r["uri"] for r in gateway.resource_list()}


def test_project_reads_cannot_escape_the_project(tmp_path, skills):
    project = tmp_path / "proj"
    (project / ".mrelay" / "skills" / "linked").mkdir(parents=True)
    (tmp_path / "outside.md").write_text("secret", encoding="utf-8")
    (project / ".mrelay" / "skills" / "linked" / "SKILL.md").symlink_to(tmp_path / "outside.md")
    (project / ".mrelay" / "AGENT.md").symlink_to(tmp_path / "outside.md")
    gateway = _gateway(project, skills=skills)
    for uri in ("skill://linked/SKILL.md", "agent://AGENT.md", "skill://alpha/../../outside.md"):
        with pytest.raises(RpcError):
            gateway.resource_read(uri)
    assert "linked" not in {
        r["uri"].split("/")[2] for r in gateway.resource_list() if r["uri"].startswith("skill://linked")
    }


def test_empty_token_denies_everything(tmp_path):
    gateway = _gateway(tmp_path)
    body = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
    # before arm(): no host is accepted at all
    headers = {"host": "127.0.0.1:9", "authorization": "Bearer ", "content-length": str(len(body))}
    assert gateway.handle("POST", "/mcp", headers, lambda n: body).status != 200
    # armed with an empty token (after stop): every auth header must fail
    gateway.arm("", 9)
    for auth in ("Bearer ", "Bearer", "", "Bearer x"):
        headers = {"host": "127.0.0.1:9", "authorization": auth, "content-length": str(len(body))}
        assert gateway.handle("POST", "/mcp", headers, lambda n: body).status == 401
