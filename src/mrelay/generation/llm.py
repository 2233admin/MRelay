"""Client for the local OpenAI-compatible service. Loopback only; every call goes through egress."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator, Mapping
from typing import Any
from urllib.parse import urlsplit

from ..core import egress
from . import capabilities

MAX_BYTES = 8 * 1024 * 1024


class ServiceError(RuntimeError):
    pass


def _call(
    policy: egress.Policy,
    port: int,
    method: str,
    route: str,
    *,
    feature: str,
    body: Any = None,
    timeout: float = 120.0,
) -> Any:
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    headers = {"Content-Type": "application/json"} if data is not None else {}
    response = egress.request(
        policy,
        method,
        f"http://127.0.0.1:{port}{route}",
        feature=feature,
        body=data,
        headers=headers,
        timeout=timeout,
        max_bytes=MAX_BYTES,
    )
    if response.status != 200:
        raise ServiceError(f"本机 LLM 服务 HTTP {response.status}")
    try:
        return json.loads(response.body)
    except ValueError:
        raise ServiceError("本机 LLM 服务返回了无效 JSON") from None


def models(policy: egress.Policy, port: int, *, timeout: float = 30.0) -> list[str]:
    answer = _call(policy, port, "GET", "/v1/models", feature="llm.models", timeout=timeout)
    rows = answer.get("data") if isinstance(answer, Mapping) else None
    if not isinstance(rows, list):
        raise ServiceError("模型列表格式无效")
    return [
        row["id"] for row in rows if isinstance(row, Mapping) and isinstance(row.get("id"), str) and row["id"]
    ]


def chat(
    policy: egress.Policy,
    port: int,
    *,
    model: str,
    system: str,
    user: str,
    schema: Mapping | None = None,
    name: str = "answer",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: float = 120.0,
) -> str:
    if not model or not 1 <= max_tokens <= 8192:
        raise ServiceError("模型名为空或 max_tokens 超出范围")
    body: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": dict(schema)},
        }
    answer = _call(
        policy, port, "POST", "/v1/chat/completions", feature="llm.chat", body=body, timeout=timeout
    )
    return _content(answer)


def remote_chat(
    policy: egress.Policy,
    base_url: str,
    api_key: str,
    *,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: float = 120.0,
    connect: Any = None,
) -> str:
    """Chat with a remote OpenAI-compatible service. The key goes only into the Authorization header."""
    if not model or not 1 <= max_tokens <= 8192:
        raise ServiceError("模型名为空或 max_tokens 超出范围")
    key = _key(api_key)
    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    data = json.dumps(body, ensure_ascii=False).encode()
    extra = {} if connect is None else {"connect": connect}
    response = egress.request(
        policy,
        "POST",
        base_url.rstrip("/") + "/chat/completions",
        feature="llm.chat",
        body=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
        timeout=timeout,
        max_bytes=MAX_BYTES,
        **extra,
    )
    if response.status != 200:
        raise ServiceError(f"远程 LLM 服务 HTTP {response.status}")
    try:
        answer = json.loads(response.body)
    except ValueError:
        raise ServiceError("远程 LLM 服务返回了无效 JSON") from None
    return _content(answer)


def remote_models(
    policy: egress.Policy,
    base_url: str,
    api_key: str,
    *,
    timeout: float = 20.0,
    connect: Any = None,
) -> list[dict[str, Any]]:
    """GET /models on a remote OpenAI-compatible service: identity and declared token limits only."""
    key = _key(api_key)
    extra = {} if connect is None else {"connect": connect}
    response = egress.request(
        policy,
        "GET",
        base_url.rstrip("/") + "/models",
        feature="llm.models",
        headers={"Accept": "application/json", "Authorization": "Bearer " + key},
        timeout=timeout,
        max_bytes=MAX_BYTES,
        **extra,
    )
    if response.status != 200:
        raise ServiceError(f"远程 LLM 服务 HTTP {response.status}")
    try:
        answer = json.loads(response.body)
    except ValueError:
        raise ServiceError("远程 LLM 服务返回了无效 JSON") from None
    try:
        return capabilities.parse_catalog(answer)
    except ValueError as error:
        raise ServiceError(str(error)) from None


def _key(api_key: str) -> str:
    """The key comes from an environment variable and is only ever sent in the Authorization header."""
    key = api_key.strip()
    if not key or len(key) > 512 or not key.isascii() or not key.isprintable():
        raise ServiceError("请在环境变量中设置有效的 LLM 密钥")
    return key


def _content(answer: Any) -> str:
    try:
        content = answer["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ServiceError("回复格式无效") from None
    if not isinstance(content, str):
        raise ServiceError("回复格式无效")
    return content


def remote_allowed(policy: egress.Policy, url: str) -> bool:
    return (urlsplit(url).hostname or "", "llm.chat") in policy.standing


def parse_sse(chunks: Iterable[bytes]) -> Iterator[str]:
    """Text deltas of an OpenAI-style event stream. Lines may split across chunks; [DONE] ends it."""
    buffer = b""
    for chunk in chunks:
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            text = line.strip().decode("utf-8", "replace")
            if not text.startswith("data:"):
                continue
            payload = text[5:].strip()
            if payload == "[DONE]":
                return
            try:
                event = json.loads(payload)
                delta = event["choices"][0]["delta"].get("content")
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                raise ServiceError("流式回复格式无效") from None
            if isinstance(delta, str) and delta:
                yield delta


def _stream_post(
    policy: egress.Policy,
    url: str,
    *,
    body: dict[str, Any],
    headers: dict[str, str],
    cancel: threading.Event | None,
    timeout: float,
    connect: Any = None,
) -> Iterator[str]:
    data = json.dumps(body, ensure_ascii=False).encode()
    extra = {} if connect is None else {"connect": connect}
    chunks = egress.stream(
        policy,
        "POST",
        url,
        feature="llm.chat",
        body=data,
        headers={"Content-Type": "application/json", **headers},
        timeout=timeout,
        max_bytes=MAX_BYTES,
        cancel=cancel,
        **extra,
    )
    return _translate(parse_sse(chunks))


def _translate(deltas: Iterator[str]) -> Iterator[str]:
    try:
        yield from deltas
    except egress.StreamFailed as error:
        raise ServiceError(f"LLM 服务 HTTP {error.status}") from None


def chat_stream(
    policy: egress.Policy,
    port: int,
    *,
    model: str,
    system: str,
    user: str,
    cancel: threading.Event | None = None,
    max_tokens: int = 1024,
    timeout: float = 120.0,
    connect: Any = None,
) -> Iterator[str]:
    """Text deltas from the local service. Checks run when called; cancel stops between deltas."""
    if not model or not 1 <= max_tokens <= 8192:
        raise ServiceError("模型名为空或 max_tokens 超出范围")
    body = {
        "model": model,
        "stream": True,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    return _stream_post(
        policy,
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body=body,
        headers={},
        cancel=cancel,
        timeout=timeout,
        connect=connect,
    )


def remote_chat_stream(
    policy: egress.Policy,
    base_url: str,
    api_key: str,
    *,
    model: str,
    system: str,
    user: str,
    cancel: threading.Event | None = None,
    max_tokens: int = 1024,
    timeout: float = 120.0,
    connect: Any = None,
) -> Iterator[str]:
    """Text deltas from a remote OpenAI-compatible service; needs the standing permission."""
    if not model or not 1 <= max_tokens <= 8192:
        raise ServiceError("模型名为空或 max_tokens 超出范围")
    key = _key(api_key)
    body = {
        "model": model,
        "stream": True,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    return _stream_post(
        policy,
        base_url.rstrip("/") + "/chat/completions",
        body=body,
        headers={"Authorization": "Bearer " + key},
        cancel=cancel,
        timeout=timeout,
        connect=connect,
    )
