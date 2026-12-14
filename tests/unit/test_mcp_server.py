import importlib.util
import io
import json
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "mcp_server.py"
spec = importlib.util.spec_from_file_location("mcp_server", TOOLS)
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
