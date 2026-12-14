import ast
import json

from core import audit
from ui import catalog, logic

from conftest import PACKAGE


def test_catalog_ids_are_registry_shaped():
    import re

    pattern = re.compile(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*")
    for key, e in catalog.ENTRIES.items():
        assert pattern.fullmatch(e.id), key
        assert e.label and not e.label.endswith(("…", "...")), key
    assert len(catalog.ENTRIES) == sum(len(v) for v in catalog.SECTIONS.values())


def test_ui_never_draws_with_gpu_or_blf():
    for path in (PACKAGE / "ui").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
                assert not any(n.split(".")[0] in ("gpu", "blf", "gpu_extras") for n in names), path.name
    assert not (PACKAGE.parents[1] / "MRelay" / "workbench").exists()


def test_tail_is_newest_first_and_skips_bad_lines(tmp_path):
    log = tmp_path / "egress.jsonl"
    for i in range(5):
        audit.append(log, {"feature": f"f{i}"})
    with log.open("a", encoding="utf-8") as f:
        f.write("{broken\n[1]\n")
    rows = logic.tail(log, limit=3)
    assert [r["feature"] for r in rows] == ["f4", "f3", "f2"]
    assert logic.tail(tmp_path / "missing.jsonl") == []


def test_tail_reads_only_the_end(tmp_path, monkeypatch):
    monkeypatch.setattr(logic, "TAIL_BYTES", 64)
    log = tmp_path / "runs.jsonl"
    log.write_text("".join(json.dumps({"n": i}) + "\n" for i in range(100)))
    rows = logic.tail(log)
    assert rows[0] == {"n": 99} and len(rows) < 10


def test_cache_rereads_only_on_change(tmp_path):
    log = tmp_path / "runs.jsonl"
    cache = logic.Cache()
    assert cache.get(log) == []
    audit.append(log, {"op": "a.b"})
    first = cache.get(log)
    assert cache.get(log) is first
    audit.append(log, {"op": "c.d"})
    assert cache.get(log)[0]["op"] == "c.d"


def test_egress_row():
    row = logic.egress_row(
        {
            "ts": "2026-12-15T08:00:00.000+00:00",
            "feature": "comfyui",
            "method": "POST",
            "host": "127.0.0.1",
            "port": 8192,
            "path": "/prompt",
            "decision": "allowed",
            "status": 200,
            "bytes_out": 10,
            "bytes_in": 20,
        }
    )
    assert (row.title, row.target, row.state, row.ok) == ("comfyui", "127.0.0.1:8192", "已放行", True)
    assert "HTTP 200" in row.detail and "/prompt" in row.detail
    denied = logic.egress_row(
        {"feature": "x", "host": "a.com", "decision": "denied", "reason": "online access off"}
    )
    assert (denied.state, denied.ok) == ("已拒绝", False) and "online access off" in denied.detail
    failed = logic.egress_row(
        {"feature": "x", "host": "a.com", "decision": "allowed", "error": "TimeoutError"}
    )
    assert (failed.state, failed.ok) == ("出错", False)


def test_process_and_run_rows():
    p = logic.process_row(
        {"program": "/opt/bin/server", "decision": "allowed", "pid": 7, "env_keys": ["PATH"]}
    )
    assert (p.target, p.state, p.ok) == ("server", "已启动", True) and "PID 7" in p.detail
    r = logic.run_row(
        {"op": "geometry.bevel", "actor": "agent", "ok": False, "message": "x"},
        {"geometry.bevel": "添加倒角"},
    )
    assert (r.title, r.target, r.state, r.ok) == ("添加倒角", "Agent", "失败", False)
    assert logic.clock("not a time")[0] == "--:--:--"


def plan(status="proposed", paused=False, owner="agent", cursor=0):
    from types import SimpleNamespace

    steps = [{"op": "a.b", "params": {}}, {"op": "c.d", "params": {}}]
    return SimpleNamespace(
        id="p", title="t", steps=steps, status=status, paused=paused, owner=owner, cursor=cursor
    )


def test_plan_view_states():
    view = logic.plan_view
    assert view(plan())["state"] == "review"
    running = view(plan("approved", cursor=1))
    assert running["state"] == "running"
    assert [s["status"] for s in running["steps"]] == ["done", "running"]
    assert view(plan("approved", paused=True, cursor=1))["state"] == "paused"
    assert view(plan("approved", paused=True, owner="human"))["state"] == "human"
    failed = view(plan("failed", cursor=1))
    assert failed["state"] == "failed" and failed["steps"][1]["status"] == "failed"
    assert [s["status"] for s in view(plan("done", cursor=2))["steps"]] == ["done", "done"]


def test_latest_plan_uses_module_derive():
    assert logic.latest_plan([]) is None
    derive = lambda records: {"old": plan(), "p": plan("approved", cursor=1)}  # noqa: E731
    assert logic.latest_plan([], derive)["state"] == "running"
    broken = lambda records: (_ for _ in ()).throw(KeyError("steps_json"))  # noqa: E731
    assert logic.latest_plan([], broken) is None


def test_reply_outputs_and_jobs(tmp_path):
    records = [
        {"op": "generation.fetch", "ok": False, "outputs": {"task": "bad"}},
        {"op": "generation.image", "ok": True, "params": {"prompt": "x"}, "outputs": {"task": "t1"}},
        {"op": "conversation.send", "ok": True, "outputs": {"reply": "好"}},
    ]
    assert logic.latest_reply(records) == "好"
    last = logic.last_outputs(records, {"generation.image", "generation.fetch"})
    assert last == {"params": {"prompt": "x"}, "outputs": {"task": "t1"}}
    assert logic.jobs(tmp_path) == [] and logic.sessions(tmp_path) == [] and logic.skills() == []
    row = logic.job_row(
        {"id": "j1", "status": "done", "name": "a.glb", "created": "2026-12-15T00:00:00+00:00"}
    )
    assert (row.title, row.state, row.ok, row.key) == ("a.glb", "已完成", True, "j1")
    assert not logic.job_row({"id": "j2", "status": "failed", "error": "x"}).ok


def test_cache_full_is_in_written_order(tmp_path):
    log = tmp_path / "runs.jsonl"
    for i in range(3):
        audit.append(log, {"n": i})
    cache = logic.Cache(limit=1)
    assert [r["n"] for r in cache.get(log, full=True)] == [0, 1, 2]
    assert [r["n"] for r in cache.get(log)] == [2]
    cache.clear()
    assert cache.get(log, full=True)[0]["n"] == 0


def test_client_config_points_at_proxy_and_project():
    text = logic.client_config("/usr/bin/python3", "/src/mrelay/agent/mcp_proxy.py", "/proj")
    config = json.loads(text)["mcpServers"]["mrelay"]
    assert config == {
        "command": "/usr/bin/python3",
        "args": ["/src/mrelay/agent/mcp_proxy.py", "--project", "/proj"],
    }
