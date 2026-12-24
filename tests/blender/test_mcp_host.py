"""The MCP service inside Blender: start/stop, descriptor file, and main-thread execution of tool calls."""

import http.client
import json
import stat
import sys
import threading
import time
from types import SimpleNamespace

import pytest

bpy = pytest.importorskip("bpy")

from mrelay.agent import mcp_ops  # noqa: E402
from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY, Operation, Result  # noqa: E402

PROBE = "test.thread_probe"
if PROBE not in {op.id for op in REGISTRY.all()}:
    REGISTRY.add(
        Operation(
            id=PROBE,
            label="probe",
            description="report the executing thread",
            params=(),
            run=lambda ctx, v: Result(True, "probe", {"thread": threading.get_ident()}),
            effect="readonly",
        )
    )


def human(ident, raw=None):
    ctx = SimpleNamespace(scene=bpy.data.scenes["Scene"], window=None)
    return REGISTRY.invoke(
        ident, raw or {}, ctx, actor="human", log_path=prefs.project_root() / ".mrelay" / "runs.jsonl"
    )


@pytest.fixture(autouse=True)
def fresh(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    mcp_ops.shutdown()
    enabled.mcp_enabled = False
    enabled.mcp_port = 0
    enabled.permission_tier = "需确认"
    yield
    mcp_ops.shutdown()


def descriptor():
    return prefs.project_root() / ".mrelay" / "mcp.json"


def drive_call(name, arguments, *, token=None, method="tools/call", params=None):
    """Send one JSON-RPC request from a worker thread while the main thread drains the job queue."""
    status = mcp_ops.status()
    data = json.loads(descriptor().read_text(encoding="utf-8"))
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params or {"name": name, "arguments": arguments},
    }
    payload = json.dumps(body).encode("utf-8")
    holder = {}

    def worker():
        conn = http.client.HTTPConnection(
            "127.0.0.1", int(status["url"].split(":")[2].split("/")[0]), timeout=30
        )
        headers = {
            "Host": "127.0.0.1:" + status["url"].split(":")[2].split("/")[0],
            "Authorization": f"Bearer {token or data['token']}",
            "Content-Type": "application/json",
            "Content-Length": str(len(payload)),
        }
        try:
            conn.request("POST", "/mcp", body=payload, headers=headers)
            resp = conn.getresponse()
            holder["status"], holder["body"] = resp.status, resp.read()
        finally:
            conn.close()

    thread = threading.Thread(target=worker)
    thread.start()
    deadline = time.monotonic() + 30
    while thread.is_alive() and time.monotonic() < deadline:
        mcp_ops._runner.drain()
        time.sleep(0.002)
    thread.join(timeout=5)
    assert not thread.is_alive(), "tool call did not finish"
    parsed = json.loads(holder["body"]) if holder["status"] == 200 else holder["body"].decode()
    return holder["status"], parsed


def test_start_does_nothing_unless_enabled_in_prefs():
    out = human("mcp.start")
    assert out.ok is False and "未在偏好设置中启用" in out.message
    assert not descriptor().exists()
    assert mcp_ops.status()["running"] is False


def test_start_writes_descriptor_and_stop_deletes_it(enabled):
    enabled.mcp_enabled = True
    started = human("mcp.start")
    assert started.ok, started.message
    assert mcp_ops.status()["running"] is True
    data = json.loads(descriptor().read_text(encoding="utf-8"))
    assert data["url"].startswith("http://127.0.0.1:") and len(data["token"]) == 64
    if sys.platform != "win32":
        assert stat.S_IMODE(descriptor().stat().st_mode) == 0o600
    assert human("mcp.start").ok is False

    assert human("mcp.stop").ok
    assert not descriptor().exists()
    assert mcp_ops.status() == {"running": False, "url": ""}


def test_tool_call_over_http_runs_on_main_thread(enabled):
    enabled.mcp_enabled = True
    assert human("mcp.start").ok
    status, body = drive_call(PROBE, {})
    assert status == 200
    payload = json.loads(body["result"]["content"][0]["text"])
    assert payload["ok"] is True and payload["thread"] == threading.get_ident()


def test_observe_scene_over_http_and_image_shape(enabled):
    enabled.mcp_enabled = True
    human("mcp.start")
    status, body = drive_call("observe.scene", {})
    assert status == 200 and body["result"]["isError"] is False
    text = json.loads(body["result"]["content"][0]["text"])
    assert {o["name"] for o in text["objects"]} >= {"Cube", "Light", "Camera"}


def test_tier_is_enforced_for_mcp_calls(enabled):
    enabled.mcp_enabled = True
    enabled.permission_tier = "需确认"
    human("mcp.start")
    status, body = drive_call("checkpoint.restore", {"checkpoint": "0123456789abcdef"})
    assert status == 200 and body["result"]["isError"] is True
    status, body = drive_call("sandbox.merge", {})
    text = json.loads(body["result"]["content"][0]["text"])
    assert body["result"]["isError"] is True and text.get("pending") is True

    enabled.permission_tier = "完全访问"
    status, body = drive_call("sandbox.merge", {})
    assert body["result"]["isError"] is True and "没有进行中的沙盒" in body["result"]["content"][0]["text"]


def test_bad_token_is_rejected_by_the_live_server(enabled):
    enabled.mcp_enabled = True
    human("mcp.start")
    status, body = drive_call(PROBE, {}, token="0" * 64)
    assert status == 401 and body == "unauthorized"


def test_unregister_stops_the_server_and_timer(enabled):
    enabled.mcp_enabled = True
    human("mcp.start")
    mcp_ops.shutdown()
    assert not descriptor().exists()
    assert not bpy.app.timers.is_registered(mcp_ops._runner.drain)


def test_effect_labels_name_registered_operations_and_generation_is_human_only():
    from mrelay.agent import effects

    registered = {op.id for op in REGISTRY.all()}
    for idents in effects.LABELS.values():
        assert set(idents) <= registered
    human_only = {
        "generation.cloud_preview",
        "generation.cloud_send",
        "generation.cloud_fetch",
        "generation.custom",
    }
    agent_ids = {t["name"] for t in REGISTRY.tool_schemas()}
    assert not (human_only & agent_ids)
    assert {"generation.image", "generation.list_models"} <= agent_ids


def test_tools_get_a_real_blender_context(enabled):
    """A stand-in context once made every selection, light, camera and export tool fail over MCP."""
    enabled.mcp_enabled = True
    enabled.permission_tier = "自动执行"
    assert human("mcp.start").ok

    def call(name, **arguments):
        result = drive_call(name, arguments)[1]["result"]
        assert not result["isError"], (name, result["content"])
        return json.loads(result["content"][-1]["text"])

    first = call("geometry.add_primitive", shape="box")["object"]
    second = call("geometry.add_primitive", shape="cylinder")["object"]
    spec = {"items": [{"name": "Fresh", "shape": "box"}]}
    call("build.apply", spec=json.dumps(spec))
    call("model.select", names='["Fresh"]')
    assert call("model.select", names=json.dumps([second, first]))["active"] == first
    call("geometry.add_modifier", kind="BOOLEAN", boolean="UNION")
    assert bpy.data.objects[first].modifiers[0].object == bpy.data.objects[second]
    call("lighting.three_point", subject=first)
    call("shots.create_shot")


def test_sandbox_edits_stay_out_of_the_working_scene(enabled):
    enabled.mcp_enabled = True
    assert human("mcp.start").ok
    assert human("sandbox.open", {"name": "try"}).ok
    before = set(bpy.data.scenes["Scene"].objects)
    result = drive_call("geometry.add_primitive", {"shape": "box"})[1]["result"]
    assert not result["isError"], result["content"]
    assert set(bpy.data.scenes["Scene"].objects) == before
