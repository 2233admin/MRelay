"""ComfyUI client on loopback. Workflows are validated by logic.validate_workflow and sent as data only."""

from __future__ import annotations

import json
import secrets
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlencode

from ..core import egress
from . import logic

MAX_JSON = 8 * 1024 * 1024
MAX_UPLOAD = 64 * 1024 * 1024
MAX_OUTPUT = 256 * 1024 * 1024
CHECKPOINT_NODES = {
    "CheckpointLoaderSimple": "ckpt_name",
    "ImageOnlyCheckpointLoader": "ckpt_name",
    "UNETLoader": "unet_name",
    "CLIPLoader": "clip_name",
    "VAELoader": "vae_name",
    "CLIPVisionLoader": "clip_name",
}


class ComfyError(RuntimeError):
    pass


def _call(
    policy: egress.Policy,
    port: int,
    method: str,
    route: str,
    *,
    feature: str,
    body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 30.0,
    max_bytes: int = MAX_JSON,
    binary: bool = False,
) -> Any:
    response = egress.request(
        policy,
        method,
        f"http://127.0.0.1:{port}{route}",
        feature=feature,
        body=body,
        headers=dict(headers or {}),
        timeout=timeout,
        max_bytes=max_bytes,
    )
    if response.status != 200:
        raise ComfyError(f"ComfyUI HTTP {response.status}")
    if binary:
        return response.body
    try:
        return json.loads(response.body)
    except ValueError:
        raise ComfyError("ComfyUI 返回了无效 JSON") from None


def _names(spec: Any) -> list[str]:
    if not isinstance(spec, list) or not spec:
        return []
    if isinstance(spec[0], list):
        options = spec[0]
    elif len(spec) > 1 and isinstance(spec[1], Mapping):
        options = spec[1].get("options", [])
    else:
        options = []
    return [n for n in options if isinstance(n, str) and n]


def checkpoints(
    policy: egress.Policy, port: int, node: str = "CheckpointLoaderSimple", *, timeout: float = 30.0
) -> list[str]:
    if node not in CHECKPOINT_NODES:
        raise ComfyError("不支持的检查点节点")
    info = _call(policy, port, "GET", f"/object_info/{node}", feature="comfy.object_info", timeout=timeout)
    if not isinstance(info, Mapping):
        return []
    required = info.get(node, {}).get("input", {}).get("required", {})
    field = CHECKPOINT_NODES[node]
    return _names(required.get(field) if isinstance(required, Mapping) else None)


def upload(policy: egress.Policy, port: int, data: bytes, suffix: str, *, timeout: float = 60.0) -> str:
    if len(data) > MAX_UPLOAD:
        raise ComfyError("输入图片超过 64 MiB")
    mime = logic.sniff(data, suffix)
    name = f"mrelay_{secrets.token_hex(8)}{suffix.lower()}"
    body, content_type = logic.multipart("image", name, data, mime)
    answer = _call(
        policy,
        port,
        "POST",
        "/upload/image",
        feature="comfy.upload",
        body=body,
        headers={"Content-Type": content_type},
        timeout=timeout,
    )
    stored = answer.get("name") if isinstance(answer, Mapping) else None
    if not isinstance(stored, str) or not logic.NAME.fullmatch(stored):
        raise ComfyError("ComfyUI 返回的文件名无效")
    return stored


def submit(policy: egress.Policy, port: int, graph: Any, *, timeout: float = 30.0) -> str:
    nodes = logic.validate_workflow(graph)
    body = json.dumps({"prompt": nodes, "client_id": secrets.token_hex(16)}).encode()
    answer = _call(
        policy,
        port,
        "POST",
        "/prompt",
        feature="comfy.submit",
        body=body,
        headers={"Content-Type": "application/json"},
        timeout=timeout,
    )
    prompt_id = answer.get("prompt_id") if isinstance(answer, Mapping) else None
    if not isinstance(prompt_id, str) or not logic.TASK_ID.fullmatch(prompt_id):
        raise ComfyError("ComfyUI 未返回有效任务编号")
    return prompt_id


def history(policy: egress.Policy, port: int, prompt_id: str, *, timeout: float = 30.0) -> Mapping | None:
    if not logic.TASK_ID.fullmatch(prompt_id):
        raise ComfyError("任务编号无效")
    answer = _call(policy, port, "GET", f"/history/{prompt_id}", feature="comfy.history", timeout=timeout)
    entry = answer.get(prompt_id) if isinstance(answer, Mapping) else None
    if entry is not None and logic.run_failed(entry):
        raise ComfyError("ComfyUI 执行失败，请检查所选模型和服务日志")
    return entry


def fetch(policy: egress.Policy, port: int, item: Mapping, *, timeout: float = 120.0) -> bytes:
    query = urlencode(
        {"filename": item["filename"], "subfolder": item.get("subfolder", ""), "type": "output"}
    )
    return _call(
        policy,
        port,
        "GET",
        "/view?" + query,
        feature="comfy.view",
        timeout=timeout,
        max_bytes=MAX_OUTPUT,
        binary=True,
    )
