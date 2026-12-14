"""Optional Tripo v3 client. Each request is previewed; sending needs the Consent the user confirmed."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..core import egress
from . import logic

HOSTS = {"global": "openapi.tripo3d.ai", "cn": "openapi.tripo3d.com"}
MAX_JSON = 1024 * 1024
MAX_UPLOAD = 20 * 1024 * 1024
MAX_GLB = 256 * 1024 * 1024
FAILED = frozenset({"failed", "cancelled", "canceled", "expired", "banned"})
Connect = Callable[[egress.Target, float], Any]


class CloudError(RuntimeError):
    pass


@dataclass
class Request:
    method: str
    url: str
    body: bytes | None
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Preview:
    kind: str
    region: str
    host: str
    files: tuple[tuple[str, int], ...]
    text: str
    steps: tuple[str, ...]
    consent: egress.Consent
    more: tuple[egress.Consent, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "more": [
                {"method": c.method, "path": c.path, "sha256": c.body_sha256, "host": c.host}
                for c in self.more
            ],
            "kind": self.kind,
            "region": self.region,
            "host": self.host,
            "files": [{"name": n, "bytes": size} for n, size in self.files],
            "text": self.text,
            "steps": list(self.steps),
            "options": {"model": logic.TRIPO_MODEL},
            "method": self.consent.method,
            "path": self.consent.path,
            "sha256": self.consent.body_sha256,
        }


def _base(region: str) -> str:
    if region not in HOSTS:
        raise CloudError("region 只能为 global 或 cn")
    return f"https://{HOSTS[region]}/v3"


def _text(prompt: str) -> str:
    text = prompt.strip()
    if not text or len(text) > logic.MAX_TEXT:
        raise CloudError(f"请填写提示词（1 至 {logic.MAX_TEXT} 字符）")
    return text


def _image(path: Path) -> bytes:
    if not path.is_file():
        raise CloudError("找不到输入图片")
    with path.open("rb") as stream:
        data = stream.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise CloudError("图片请控制在 20 MB 以内")
    logic.sniff(data, path.suffix)
    return data


def _uploads(region: str, sources: Sequence[Path]) -> list[tuple[Request, str, int]]:
    if not 2 <= len(sources) <= 4:
        raise CloudError("多视图需要 2 至 4 张图片")
    base = _base(region)
    out = []
    for path in sources:
        data = _image(path)
        name, boundary = logic.stable_name(data, path.suffix)
        body, content_type = logic.multipart("file", name, data, logic.sniff(data, path.suffix), boundary)
        out.append(
            (Request("POST", f"{base}/files", body, {"Content-Type": content_type}), path.name, len(data))
        )
    return out


def build(
    region: str, kind: str, *, prompt: str = "", source: Path | None = None, sources: Sequence[Path] = ()
) -> tuple[Preview, Request]:
    """Build the first outbound request and its preview. Nothing is sent here."""
    base = _base(region)
    if kind == "text3d":
        url = f"{base}/generation/text-to-model"
        text = _text(prompt)
        body = logic.tripo_create("text3d", prompt=text)
        request = Request("POST", url, body, {"Content-Type": "application/json"})
        files: tuple[tuple[str, int], ...] = ()
        steps = (
            f"POST /v3/generation/text-to-model 创建任务，固定参数 model={logic.TRIPO_MODEL}，"
            "prompt 为上文文字",
        )
    elif kind == "image3d":
        if source is None:
            raise CloudError("请选择输入图片")
        data = _image(source)
        name, boundary = logic.stable_name(data, source.suffix)
        body, content_type = logic.multipart("file", name, data, logic.sniff(data, source.suffix), boundary)
        url = f"{base}/files"
        request = Request("POST", url, body, {"Content-Type": content_type})
        files = ((source.name, len(data)),)
        text = ""
        steps = (
            "POST /v3/files 上传图片",
            f"POST /v3/generation/image-to-model 创建任务，固定参数 model={logic.TRIPO_MODEL}，"
            "input 仅为上传返回的文件标识",
        )
    elif kind == "multiview":
        uploads = _uploads(region, sources)
        url = f"{base}/files"
        request = uploads[0][0]
        files = tuple((name, size) for _, name, size in uploads)
        text = ""
        steps = (
            *(f"POST /v3/files 上传第 {i} 张视图" for i in range(1, len(uploads) + 1)),
            f"POST /v3/generation/multiview-to-model 创建任务，固定参数 model={logic.TRIPO_MODEL}，"
            "视图只含上传返回的文件标识",
        )
        body = request.body
        preview = Preview(
            kind,
            region,
            HOSTS[region],
            files,
            text,
            steps,
            egress.preview("POST", url, body),
            tuple(egress.preview("POST", r.url, r.body) for r, _, _ in uploads[1:]),
        )
        return preview, request
    else:
        raise CloudError("kind 只能为 text3d、image3d 或 multiview")
    preview = Preview(kind, region, HOSTS[region], files, text, steps, egress.preview("POST", url, body))
    return preview, request


def _key(value: str) -> str:
    key = value.strip()
    if not key or len(key) > 512 or not key.isascii() or not key.isprintable():
        raise CloudError("请设置有效的 TRIPO_API_KEY 环境变量")
    return key


def _exchange(
    policy: egress.Policy,
    request: Request,
    consent: egress.Consent | None,
    api_key: str,
    connect: Connect | None,
) -> dict[str, Any]:
    headers = {**request.headers, "Authorization": "Bearer " + _key(api_key)}
    extra = {} if connect is None else {"connect": connect}
    response = egress.request(
        policy,
        request.method,
        request.url,
        feature="cloud.tripo",
        body=request.body,
        headers=headers,
        consent=consent,
        timeout=90.0,
        max_bytes=MAX_JSON,
        **extra,
    )
    if response.status != 200:
        raise CloudError(f"Tripo HTTP {response.status}")
    try:
        payload = json.loads(response.body)
    except ValueError:
        raise CloudError("Tripo 返回了无效 JSON") from None
    if not isinstance(payload, dict) or payload.get("code") != 0:
        code = payload.get("code") if isinstance(payload, dict) else None
        raise CloudError(f"Tripo API 返回错误 {code if isinstance(code, int) else '?'}")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise CloudError("Tripo 响应缺少 data")
    return data


def _task_id(data: dict[str, Any]) -> str:
    task = data.get("task_id")
    if not isinstance(task, str) or not logic.TASK_ID.fullmatch(task):
        raise CloudError("Tripo 未返回有效任务编号")
    return task


def send(
    policy: egress.Policy,
    region: str,
    kind: str,
    *,
    prompt: str = "",
    source: Path | None = None,
    consent: egress.Consent | None,
    api_key: str,
    connect: Connect | None = None,
    sources: Sequence[Path] = (),
    more: Sequence[egress.Consent] = (),
) -> str:
    """Send each upload under its own Consent. Only the create POST after uploads is derived."""
    if kind == "multiview":
        return _send_multiview(policy, region, sources, consent, more, api_key, connect)
    _, first = build(region, kind, prompt=prompt, source=source)
    data = _exchange(policy, first, consent, api_key, connect)
    if kind == "text3d":
        return _task_id(data)
    token = _file_token(data)
    url = f"{_base(region)}/generation/image-to-model"
    body = logic.tripo_create("image3d", token=token)
    logic.check_create_body(body, token)
    follow = Request("POST", url, body, {"Content-Type": "application/json"})
    data = _exchange(policy, follow, egress.preview("POST", url, body), api_key, connect)
    return _task_id(data)


def _file_token(data: dict[str, Any]) -> str:
    token = data.get("file_token")
    if not isinstance(token, str) or not logic.TASK_ID.fullmatch(token):
        raise CloudError("Tripo 未返回有效文件标识")
    return token


def _send_multiview(
    policy: egress.Policy,
    region: str,
    sources: Sequence[Path],
    consent: egress.Consent | None,
    more: Sequence[egress.Consent],
    api_key: str,
    connect: Connect | None,
) -> str:
    uploads = _uploads(region, sources)
    consents = (consent, *more)
    if len(consents) != len(uploads) or any(c is None for c in consents):
        raise CloudError("每张视图都需要对应的确认")
    tokens = [
        _file_token(_exchange(policy, request, c, api_key, connect))
        for (request, _, _), c in zip(uploads, consents, strict=True)
    ]
    url = f"{_base(region)}/generation/multiview-to-model"
    body = logic.tripo_multiview(tokens)
    follow = Request("POST", url, body, {"Content-Type": "application/json"})
    return _task_id(_exchange(policy, follow, egress.preview("POST", url, body), api_key, connect))


def poll(
    policy: egress.Policy,
    region: str,
    task_id: str,
    *,
    api_key: str,
    connect: Connect | None = None,
) -> str | None:
    """Return the model URL once the task succeeded, or None while it is still running."""
    if not logic.TASK_ID.fullmatch(task_id):
        raise CloudError("任务编号无效")
    url = f"{_base(region)}/tasks/{task_id}"
    data = _exchange(policy, Request("GET", url, None), None, api_key, connect)
    status = data.get("status")
    if status in FAILED or data.get("files_expired"):
        raise CloudError(f"Tripo 任务终止 ({status})")
    if status != "success":
        return None
    output = data.get("output")
    model = output.get("model_url") if isinstance(output, dict) else None
    if not isinstance(model, str):
        raise CloudError("Tripo 结果缺少模型地址")
    return model


def download(policy: egress.Policy, url: str, *, connect: Connect | None = None) -> bytes:
    host = urlsplit(url).hostname or ""
    if host not in policy.remote_hosts:
        raise CloudError(f"模型下载主机 {host} 未在外网白名单中，请在偏好设置中加入该主机")
    extra = {} if connect is None else {"connect": connect}
    response = egress.request(
        policy,
        "GET",
        url,
        feature="cloud.download",
        timeout=120.0,
        max_bytes=MAX_GLB,
        **extra,
    )
    if response.status != 200:
        raise CloudError(f"模型下载 HTTP {response.status}")
    if not logic.is_glb(response.body):
        raise CloudError("下载结果不是完整的 GLB 2.0")
    return response.body
