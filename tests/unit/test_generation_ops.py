import json
from pathlib import Path

import pytest

from fake_http import Server, ok
from mrelay.core import audit, egress
from mrelay.core.ops import REGISTRY
from mrelay.generation import logic, ops  # noqa: F401  registers operations

KEY = "tsk_SECRET_OPS_VALUE_999"
PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"
EXPECTED = {
    "generation.image",
    "generation.inpaint",
    "generation.image_to_video",
    "generation.image_to_glb",
    "generation.fetch",
    "generation.cloud_preview",
    "generation.cloud_send",
    "generation.cloud_fetch",
    "generation.custom",
    "generation.list_models",
    "generation.check_services",
}


class Host:
    def __init__(self, root, port, remote=()):
        self.root, self.port, self.llm = root, port, port
        self.policy = egress.Policy(
            loopback_ports=frozenset({port}),
            remote_hosts=frozenset(remote),
            online_access=lambda: bool(remote),
            log_path=root / ".mrelay" / "egress.jsonl",
        )

    def egress_policy(self):
        return self.policy

    def project_root(self):
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root

    def comfy_port(self):
        return self.port

    def llm_port(self):
        return self.llm

    def abspath(self, value):
        return value


@pytest.fixture
def host(tmp_path, fake):
    fake.routes[("GET", "/object_info/CheckpointLoaderSimple")] = ok(
        {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sd.safetensors"]]}}}}
    )
    fake.routes[("GET", "/object_info/ImageOnlyCheckpointLoader")] = ok(
        {"ImageOnlyCheckpointLoader": {"input": {"required": {"ckpt_name": [["svd.safetensors"]]}}}}
    )
    fake.routes[("POST", "/upload/image")] = ok({"name": "mrelay_up.png"})
    fake.routes[("POST", "/prompt")] = ok({"prompt_id": "pid-1"})
    return Host(tmp_path / "project", fake.server_address[1])


def run(op, values, host, actor="agent"):
    return REGISTRY.invoke(
        op, values, host, actor=actor, log_path=host.root / ".mrelay" / "runs.jsonl", project_root=host.root
    )


def test_registry_exposes_generation_operations():
    ids = {op.id for op in REGISTRY.all() if op.id.startswith("generation.")}
    assert ids == EXPECTED
    agent_ids = {s["name"] for s in REGISTRY.tool_schemas()}
    assert "generation.cloud_send" not in agent_ids
    assert "generation.image" in agent_ids


def test_image_submit_then_fetch_stores_under_project(host, fake):
    result = run("generation.image", {"prompt": "a cube", "model": "sd.safetensors"}, host)
    assert result.ok, result.message
    task = result.outputs["task"]
    folder = host.root / "generation" / task
    assert (folder / "workflow.json").is_file() and (folder / "task.json").is_file()
    sent = json.loads(next(b for m, p, b in fake.seen if p == "/prompt"))
    assert sent["prompt"]["1"]["inputs"]["ckpt_name"] == "sd.safetensors"

    fake.routes[("GET", "/history/pid-1")] = ok({})
    pending = run("generation.fetch", {"task": task}, host)
    assert pending.ok and pending.outputs["status"] == "pending"

    fake.routes[("GET", "/history/pid-1")] = ok(
        {"pid-1": {"outputs": {"10": {"images": [{"filename": "o.png", "subfolder": "", "type": "output"}]}}}}
    )
    fake.routes[("GET", "/view")] = (200, PNG)
    done = run("generation.fetch", {"task": task}, host)
    assert done.ok, done.message
    assert (folder / "result.png").read_bytes() == PNG
    assert done.outputs["path"].startswith("generation/")
    assert audit.read(host.root / ".mrelay" / "runs.jsonl")[-1]["ok"] is True


def test_unknown_checkpoint_rejected_before_submit(host, fake):
    result = run("generation.image", {"prompt": "x", "model": "evil.ckpt"}, host)
    assert not result.ok and "列表" in result.message
    assert not any(p == "/prompt" for _, p, _ in fake.seen)


def test_agent_source_outside_project_rejected(host, tmp_path):
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    result = run("generation.image_to_glb", {"source": str(outside), "model": "svd.safetensors"}, host)
    assert not result.ok and "project folder" in result.message


def test_human_may_read_source_outside_project(host, tmp_path, fake):
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    fake.routes[("GET", "/object_info/ImageOnlyCheckpointLoader")] = ok(
        {"ImageOnlyCheckpointLoader": {"input": {"required": {"ckpt_name": [["svd.safetensors"]]}}}}
    )
    result = run(
        "generation.image_to_glb", {"source": str(outside), "model": "svd.safetensors"}, host, actor="human"
    )
    assert result.ok, result.message


def test_task_name_cannot_escape(host):
    result = run("generation.fetch", {"task": "../../etc"}, host)
    assert not result.ok and "无效" in result.message


def test_cloud_send_is_human_only(host):
    result = run(
        "generation.cloud_send",
        {"host": "h", "path": "/p", "sha256": "0" * 64, "kind": "text3d", "prompt": "a"},
        host,
        actor="agent",
    )
    assert not result.ok and "not available" in result.message


def test_cloud_send_without_consent_fields_is_refused(host):
    result = run("generation.cloud_send", {"kind": "text3d", "prompt": "a"}, host, actor="human")
    assert not result.ok and "missing" in result.message
    assert not (host.policy.log_path.exists())


def test_cloud_send_mismatched_consent_denied_and_key_not_logged(host, monkeypatch):
    monkeypatch.setenv("TRIPO_API_KEY", KEY)
    host = Host(host.root, host.port, remote=("openapi.tripo3d.ai",))
    result = run(
        "generation.cloud_send",
        {
            "kind": "text3d",
            "prompt": "a chair",
            "host": "openapi.tripo3d.ai",
            "path": "/v3/generation/text-to-model",
            "sha256": "0" * 64,
        },
        host,
        actor="human",
    )
    assert not result.ok and "confirmed preview" in result.message
    for log in (host.root / ".mrelay" / "runs.jsonl", host.policy.log_path):
        assert KEY not in log.read_text(encoding="utf-8")


def test_cloud_send_without_key_env_is_refused(host, monkeypatch):
    monkeypatch.delenv("TRIPO_API_KEY", raising=False)
    result = run(
        "generation.cloud_send",
        {"kind": "text3d", "prompt": "a", "host": "h", "path": "/p", "sha256": "0" * 64},
        host,
        actor="human",
    )
    assert not result.ok and "TRIPO_API_KEY" in result.message


def test_cloud_preview_reports_allowlist_without_network(host, fake):
    result = run("generation.cloud_preview", {"kind": "text3d", "prompt": "a chair"}, host)
    assert result.ok
    assert result.outputs["allowed"] is False
    assert result.outputs["method"] == "POST" and len(result.outputs["sha256"]) == 64
    assert not any(p.startswith("/v3") for _, p, _ in fake.seen)
    assert Path(host.policy.log_path).exists() is False


def _workflow(host, graph):
    host.root.mkdir(parents=True, exist_ok=True)
    path = host.root / "wf.json"
    path.write_text(json.dumps(graph), encoding="utf-8")
    return str(path)


def test_custom_workflow_is_human_only(host):
    result = run("generation.custom", {"workflow": "/x.json", "mode": "image"}, host, actor="agent")
    assert not result.ok and "not available" in result.message


def test_custom_image_workflow_submitted(host, fake):
    graph = logic.text_to_image("sd.safetensors", "a cube", "", 512, 512, 1, 20)
    result = run(
        "generation.custom", {"workflow": _workflow(host, graph), "mode": "image"}, host, actor="human"
    )
    assert result.ok, result.message
    sent = json.loads(next(b for m, p, b in fake.seen if p == "/prompt"))
    assert sent["prompt"]["10"]["class_type"] == "SaveImage"


def test_custom_unknown_node_rejected_by_name(host, fake):
    graph = {
        "1": {"class_type": "PythonScript", "inputs": {}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }
    result = run(
        "generation.custom", {"workflow": _workflow(host, graph), "mode": "image"}, host, actor="human"
    )
    assert not result.ok and "1(PythonScript)" in result.message
    assert not any(p == "/prompt" for _, p, _ in fake.seen)


def test_custom_mode_mismatch_names_offending_node(host, fake):
    graph = logic.text_to_image("sd.safetensors", "a cube", "", 512, 512, 1, 20)
    graph["11"] = {"class_type": "SaveVideo", "inputs": {}}
    result = run(
        "generation.custom", {"workflow": _workflow(host, graph), "mode": "image"}, host, actor="human"
    )
    assert not result.ok and "11(SaveVideo)" in result.message
    assert not any(p == "/prompt" for _, p, _ in fake.seen)


def test_custom_inpaint_uploads_source_and_mask(host, fake):
    graph = logic.inpaint("sd.safetensors", "a.png", "b.png", "x", "", 0.5, 1, 20)
    host.root.mkdir(parents=True, exist_ok=True)
    source, mask = host.root / "src.png", host.root / "mask.png"
    source.write_bytes(PNG)
    mask.write_bytes(PNG)
    result = run(
        "generation.custom",
        {"workflow": _workflow(host, graph), "mode": "inpaint", "source": str(source), "mask": str(mask)},
        host,
        actor="human",
    )
    assert result.ok, result.message
    assert sum(1 for m, p, _ in fake.seen if p == "/upload/image") == 2


def test_list_models_reads_both_loaders_and_llm(host, fake):
    fake.routes[("GET", "/v1/models")] = ok({"data": [{"id": "qwen"}]})
    result = run("generation.list_models", {}, host, actor="human")
    assert result.ok, result.message
    assert result.outputs["models"] == {
        "image": ["sd.safetensors"],
        "video": ["svd.safetensors"],
        "llm": ["qwen"],
    }
    assert "图像模型 1 个" in result.message


def test_list_models_reports_down_services(host, fake):
    fake.routes[("GET", "/v1/models")] = ok({"data": [{"id": "qwen"}]})
    dead = Server()
    dead_port = dead.server_address[1]
    dead.server_close()
    host.policy = egress.Policy(
        loopback_ports=frozenset({fake.server_address[1], dead_port}),
        log_path=host.root / ".mrelay" / "egress.jsonl",
    )
    host.port = host.llm = dead_port
    result = run("generation.list_models", {}, host, actor="human")
    assert not result.ok
    assert result.outputs["models"]["llm"] == []
    assert "连接被拒绝" in result.message


def test_check_services_marks_each_registered_port(tmp_path, fake):
    def closed():
        server = Server()
        port = server.server_address[1]
        server.server_close()
        return port

    live, llm_down, other = fake.server_address[1], closed(), closed()
    fake.routes[("GET", "/")] = (200, b"ok")
    host = Host(tmp_path / "project", live)
    host.llm = llm_down
    host.policy = egress.Policy(
        loopback_ports=frozenset({live, llm_down, other}),
        log_path=host.root / ".mrelay" / "egress.jsonl",
    )
    result = run("generation.check_services", {}, host, actor="human")
    assert result.ok, result.message
    rows = {row["port"]: row for row in result.outputs["services"]}
    assert rows[live] == {"port": live, "service": "ComfyUI", "reachable": True, "reason": "HTTP 200"}
    assert rows[llm_down]["service"] == "本机 LLM"
    assert rows[llm_down]["reason"] == "连接被拒绝"
    assert rows[other]["service"] == "登记端口"
    assert rows[other]["reachable"] is False
    assert "1/3" in result.message
