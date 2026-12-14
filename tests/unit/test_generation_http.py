import json

import pytest

from fake_http import ok
from mrelay.core import audit, egress
from mrelay.generation import comfy, llm, logic


def policy(tmp_path, port=None, **kw):
    ports = frozenset({port}) if port else frozenset()
    return egress.Policy(loopback_ports=ports, log_path=tmp_path / "egress.jsonl", **kw)


def test_llm_models_and_chat(tmp_path, fake):
    fake.routes[("GET", "/v1/models")] = ok({"data": [{"id": "qwen"}]})
    fake.routes[("POST", "/v1/chat/completions")] = ok(
        {"choices": [{"message": {"content": '{"ok": true}'}}]}
    )
    p = policy(tmp_path, fake.server_address[1])
    assert llm.models(p, fake.server_address[1]) == ["qwen"]
    text = llm.chat(
        p, fake.server_address[1], model="qwen", system="s", user="u", schema={"type": "object"}, name="plan"
    )
    assert json.loads(text) == {"ok": True}
    body = json.loads(fake.seen[-1][2])
    assert body["response_format"]["json_schema"]["name"] == "plan"
    assert audit.read(p.log_path)[-1]["decision"] == "allowed"


def test_llm_bad_shape_is_refused(tmp_path, fake):
    fake.routes[("POST", "/v1/chat/completions")] = ok({"choices": []})
    p = policy(tmp_path, fake.server_address[1])
    with pytest.raises(llm.ServiceError):
        llm.chat(p, fake.server_address[1], model="m", system="s", user="u")


def test_unregistered_port_is_denied_without_request(tmp_path, fake):
    p = policy(tmp_path)
    with pytest.raises(egress.EgressDenied, match="not registered"):
        llm.models(p, fake.server_address[1])
    with pytest.raises(egress.EgressDenied, match="not registered"):
        comfy.checkpoints(p, fake.server_address[1])
    assert fake.seen == []
    assert audit.read(p.log_path)[-1]["decision"] == "denied"


def test_comfy_flow_success(tmp_path, fake):
    port = fake.server_address[1]
    fake.routes[("GET", "/object_info/CheckpointLoaderSimple")] = ok(
        {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sd.safetensors", "x.ckpt"]]}}}}
    )
    fake.routes[("POST", "/upload/image")] = ok({"name": "mrelay_abc.png"})
    fake.routes[("POST", "/prompt")] = ok({"prompt_id": "pid-1"})
    fake.routes[("GET", "/history/pid-1")] = ok(
        {
            "pid-1": {
                "status": {"status_str": "success"},
                "outputs": {"10": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}},
            }
        }
    )
    fake.routes[("GET", "/view")] = (200, b"\x89PNG\r\n\x1a\nIMG")
    p = policy(tmp_path, port)
    assert comfy.checkpoints(p, port) == ["sd.safetensors", "x.ckpt"]
    name = comfy.upload(p, port, b"\x89PNG\r\n\x1a\nDATA", ".png")
    assert name == "mrelay_abc.png"
    assert b"DATA" in fake.seen[-1][2]
    graph = logic.text_to_image("sd.safetensors", "a cube", "", 512, 512, 1, 20)
    assert comfy.submit(p, port, graph) == "pid-1"
    sent = json.loads(next(b for m, path, b in fake.seen if path == "/prompt"))
    assert sent["prompt"]["1"]["class_type"] == "CheckpointLoaderSimple"
    entry = comfy.history(p, port, "pid-1")
    item = logic.output_files(entry, (".png",))[0]
    assert comfy.fetch(p, port, item).startswith(b"\x89PNG")


def test_unknown_node_rejected_before_any_request(tmp_path, fake):
    port = fake.server_address[1]
    p = policy(tmp_path, port)
    graph = {"1": {"class_type": "PythonScript", "inputs": {}}}
    with pytest.raises(logic.GenerationError):
        comfy.submit(p, port, graph)
    assert fake.seen == []


def test_oversized_response_is_refused(tmp_path, fake):
    fake.routes[("GET", "/object_info/CheckpointLoaderSimple")] = (200, b"x" * (comfy.MAX_JSON + 10))
    port = fake.server_address[1]
    with pytest.raises(egress.EgressDenied, match="exceeds"):
        comfy.checkpoints(policy(tmp_path, port), port)


def test_timeout_raises(tmp_path, fake):
    import time

    def slow(_body):
        time.sleep(0.3)
        return ok({"data": []})

    fake.routes[("GET", "/v1/models")] = slow
    port = fake.server_address[1]
    with pytest.raises(TimeoutError):
        llm.models(policy(tmp_path, port), port, timeout=0.05)


def test_comfy_error_status(tmp_path, fake):
    fake.routes[("POST", "/prompt")] = (500, b"boom")
    port = fake.server_address[1]
    graph = logic.text_to_image("m", "a", "", 512, 512, 1, 20)
    with pytest.raises(comfy.ComfyError, match="500"):
        comfy.submit(policy(tmp_path, port), port, graph)


def test_failed_history_raises(tmp_path, fake):
    fake.routes[("GET", "/history/pid-2")] = ok({"pid-2": {"status": {"status_str": "error"}}})
    port = fake.server_address[1]
    with pytest.raises(comfy.ComfyError, match="执行失败"):
        comfy.history(policy(tmp_path, port), port, "pid-2")
