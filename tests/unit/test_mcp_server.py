import importlib.util
import io
import json
from pathlib import Path

import pytest

PROXY = Path(__file__).resolve().parents[2] / "src" / "mrelay" / "agent" / "mcp_proxy.py"
spec = importlib.util.spec_from_file_location("mcp_proxy", PROXY)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

SCHEMA = {
    "version": 1,
    "tools": [
        {
            "name": "geometry.add_cube",
            "description": "add",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "size": {"type": "number", "minimum": 0.01, "maximum": 100},
                    "axis": {"type": "string", "enum": ["X", "Y", "Z"]},
                },
                "required": ["size"],
                "additionalProperties": False,
            },
        }
    ],
}


@pytest.fixture
def root(tmp_path):
    (tmp_path / ".mrelay").mkdir()
    (tmp_path / ".mrelay" / "tool_schemas.json").write_text(json.dumps(SCHEMA), encoding="utf-8")
    return tmp_path


def run(root, *messages):
    stdin = io.BytesIO("".join(json.dumps(m) + "\n" for m in messages).encode())
    stdout = io.BytesIO()
    server.serve(root, stdin, stdout)
    return [json.loads(line) for line in stdout.getvalue().splitlines()]


def test_call_queues_proposal_and_never_executes(root):
    out = server.call(root, "geometry.add_cube", {"size": 2, "axis": "Y"})
    assert out["pending"] is True
    saved = json.loads((root / out["proposal"]).read_text())
    assert saved == {"op": "geometry.add_cube", "params": {"size": 2, "axis": "Y"}}


@pytest.mark.parametrize(
    "name, args",
    [
        ("missing", {}),
        ("geometry.add_cube", {}),
        ("geometry.add_cube", {"size": 0}),
        ("geometry.add_cube", {"size": 1, "x": 1}),
        ("geometry.add_cube", {"size": 1, "axis": "W"}),
        ("geometry.add_cube", {"size": True}),
    ],
)
def test_invalid_calls_are_refused(root, name, args):
    with pytest.raises(server.Invalid):
        server.call(root, name, args)


def test_protocol_lists_registry_tools(root):
    replies = run(
        root,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    )
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert [t["name"] for t in replies[1]["result"]["tools"]] == ["geometry.add_cube"]


def test_missing_schema_is_reported(tmp_path):
    with pytest.raises(server.Invalid, match="schema is missing"):
        server.load_tools(tmp_path)


def _live_blender(root):
    """A real loopback ingress with one registered operation, standing in for Blender."""
    from mrelay.core.ingress import Gateway, Ingress, Scope
    from mrelay.core.ops import Operation, Param, Registry, Result

    reg = Registry()
    reg.add(
        Operation(
            id="geometry.add_cube",
            label="c",
            description="add",
            params=(Param("size", "float", "s", required=True),),
            run=lambda ctx, v: Result(True, "added", {"size": v["size"]}),
            effect="undoable",
        )
    )
    gateway = Gateway(
        registry=reg, root=root, scope=lambda: Scope(None, "自动执行", False), executor=lambda f: f()
    )
    ingress = Ingress(gateway)
    ingress.start(0)
    return ingress


def test_relays_to_running_blender_and_not_the_proposal_queue(root):
    ingress = _live_blender(root)
    try:
        out = run(
            root,
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "geometry.add_cube", "arguments": {"size": 2}},
            },
        )
        assert [m["id"] for m in out] == [1, 2, 3]
        listed = out[1]["result"]["tools"][0]["description"]
        assert listed.endswith("（副作用：可撤销）")
        text = json.loads(out[2]["result"]["content"][0]["text"])
        assert text == {"ok": True, "message": "added", "size": 2}
        assert not (root / ".mrelay" / "proposals").exists()
    finally:
        ingress.stop()


def test_falls_back_to_proposals_when_blender_is_not_running(root):
    ingress = _live_blender(root)
    ingress.stop()
    assert not (root / ".mrelay" / "mcp.json").exists()
    call = {
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {"name": "geometry.add_cube", "arguments": {"size": 1}},
    }
    out = run(
        root,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        call,
    )
    assert out[1]["result"]["isError"] is False
    assert (root / ".mrelay" / "proposals").is_dir()


def test_stale_descriptor_falls_back_when_connection_refused(root):
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    (root / ".mrelay" / "mcp.json").write_text(
        json.dumps({"url": f"http://127.0.0.1:{port}/mcp", "token": "x"}), encoding="utf-8"
    )
    out = run(
        root,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/list"},
    )
    assert out[1]["result"]["tools"][0]["name"] == "geometry.add_cube"


@pytest.mark.parametrize(
    "url", ["http://example.com:80/mcp", "http://localhost:9/mcp", "https://127.0.0.1:9/mcp"]
)
def test_refuses_non_loopback_endpoints(root, url):
    (root / ".mrelay" / "mcp.json").write_text(json.dumps({"url": url, "token": "x"}), encoding="utf-8")
    out = run(root, {"jsonrpc": "2.0", "id": 6, "method": "tools/list"})
    assert out[0]["id"] == 6 and "non-loopback" in out[0]["error"]["message"]


def test_wrong_token_is_reported_as_error_not_fallback(root):
    ingress = _live_blender(root)
    try:
        descriptor = root / ".mrelay" / "mcp.json"
        data = json.loads(descriptor.read_text(encoding="utf-8"))
        data["token"] = "0" * 64
        descriptor.write_text(json.dumps(data), encoding="utf-8")
        out = run(root, {"jsonrpc": "2.0", "id": 7, "method": "tools/list"})
        assert out[0]["id"] == 7 and "401" in out[0]["error"]["message"]
    finally:
        ingress.stop()


def test_packaged_proxy_runs_as_a_plain_script(root):
    import subprocess
    import sys

    init = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}
    listing = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    done = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    feed = "\n".join(json.dumps(m) for m in (init, done, listing)) + "\n"
    out = subprocess.run(
        [sys.executable, str(PROXY), "--project", str(root)],
        input=feed,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout
    replies = [json.loads(line) for line in out.splitlines()]
    listed = next(r for r in replies if r.get("id") == 1)
    assert "geometry.add_cube" in json.dumps(listed)


def test_wrapper_delegates_to_packaged_proxy():
    wrapper_path = Path(__file__).resolve().parents[2] / "tools" / "mcp_server.py"
    wspec = importlib.util.spec_from_file_location("mcp_server_wrapper", wrapper_path)
    wrapper = importlib.util.module_from_spec(wspec)
    wspec.loader.exec_module(wrapper)
    assert wrapper.PROXY == PROXY
    assert wrapper.load().__file__ == str(PROXY)
