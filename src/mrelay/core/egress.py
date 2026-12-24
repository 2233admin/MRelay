"""The only module allowed to open network connections."""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import ssl
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from . import audit

LOOPBACK_ALIASES = {"localhost": "127.0.0.1"}
DEFAULT_MAX_BYTES = 256 * 1024 * 1024
BODYLESS = frozenset({"GET", "HEAD"})


class EgressDenied(PermissionError):
    pass


class StreamFailed(RuntimeError):
    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


@dataclass(frozen=True)
class Policy:
    loopback_ports: frozenset[int] = frozenset()
    remote_hosts: frozenset[str] = frozenset()
    online_access: Callable[[], bool] = lambda: False
    log_path: Path | None = None
    standing: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class Consent:
    method: str
    host: str
    path: str
    body_sha256: str


@dataclass(frozen=True)
class Target:
    scheme: str
    host: str
    port: int
    path: str
    loopback: bool


@dataclass
class Response:
    status: int
    headers: dict[str, str]
    body: bytes = field(repr=False)


def digest(body: bytes | None) -> str:
    return hashlib.sha256(body or b"").hexdigest()


def parse(url: str) -> Target:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise EgressDenied(f"scheme not allowed: {parts.scheme!r}")
    if parts.username or parts.password:
        raise EgressDenied("credentials in URL are not allowed")
    if not parts.hostname:
        raise EgressDenied("missing host")
    host = LOOPBACK_ALIASES.get(parts.hostname.lower(), parts.hostname.lower())
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    port = parts.port or (443 if parts.scheme == "https" else 80)
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    return Target(parts.scheme, host, port, path, loopback)


def preview(method: str, url: str, body: bytes | None = None) -> Consent:
    """Build the consent token shown to the user before a remote request."""
    target = parse(url)
    return Consent(method.upper(), target.host, target.path, digest(body))


def check(
    policy: Policy,
    method: str,
    target: Target,
    body: bytes | None,
    consent: Consent | None,
    feature: str = "",
) -> None:
    if target.loopback:
        if target.port not in policy.loopback_ports:
            raise EgressDenied(f"loopback port {target.port} is not registered")
        return
    if not policy.online_access():
        raise EgressDenied("online access is disabled in Blender preferences")
    if target.scheme != "https":
        raise EgressDenied("remote requests must use https")
    if target.host not in policy.remote_hosts:
        raise EgressDenied(f"host {target.host} is not in the allowlist")
    if method.upper() in BODYLESS and not body:
        return
    if method.upper() not in BODYLESS and (target.host, feature) in policy.standing:
        return
    expected = Consent(method.upper(), target.host, target.path, digest(body))
    if consent != expected:
        raise EgressDenied("request does not match the confirmed preview")


def _connect(target: Target, timeout: float) -> http.client.HTTPConnection:
    if target.scheme == "https":
        return http.client.HTTPSConnection(
            target.host, target.port, timeout=timeout, context=ssl.create_default_context()
        )
    return http.client.HTTPConnection(target.host, target.port, timeout=timeout)


def request(
    policy: Policy,
    method: str,
    url: str,
    *,
    feature: str,
    body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    consent: Consent | None = None,
    timeout: float = 30.0,
    max_bytes: int = DEFAULT_MAX_BYTES,
    connect: Callable[[Target, float], http.client.HTTPConnection] = _connect,
) -> Response:
    method = method.upper()
    record = {"feature": feature, "method": method, "bytes_out": len(body or b"")}
    try:
        target = parse(url)
        record.update(host=target.host, port=target.port, path=target.path.split("?", 1)[0])
        check(policy, method, target, body, consent, feature)
    except EgressDenied as error:
        audit.append(policy.log_path, {**record, "decision": "denied", "reason": str(error)})
        raise
    conn = connect(target, timeout)
    try:
        conn.request(method, target.path, body=body, headers=dict(headers or {}))
        raw = conn.getresponse()
        chunks, size = [], 0
        while chunk := raw.read(1 << 16):
            size += len(chunk)
            if size > max_bytes:
                raise EgressDenied(f"response exceeds {max_bytes} bytes")
            chunks.append(chunk)
        response = Response(raw.status, {k.lower(): v for k, v in raw.getheaders()}, b"".join(chunks))
    except Exception as error:
        audit.append(policy.log_path, {**record, "decision": "allowed", "error": type(error).__name__})
        raise
    finally:
        conn.close()
    audit.append(
        policy.log_path,
        {**record, "decision": "allowed", "status": response.status, "bytes_in": len(response.body)},
    )
    return response


STREAM_READ = 1 << 14


def stream(
    policy: Policy,
    method: str,
    url: str,
    *,
    feature: str,
    body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    consent: Consent | None = None,
    timeout: float = 30.0,
    max_bytes: int = DEFAULT_MAX_BYTES,
    cancel: threading.Event | None = None,
    connect: Callable[[Target, float], http.client.HTTPConnection] = _connect,
) -> Iterator[bytes]:
    """Streamed response chunks, with the same checks as `request`.

    The checks run here, before this returns, so a denied request never connects. The connection opens
    on the first `next()`. Setting `cancel` stops reading between chunks; closing the generator closes
    the connection. The audit record is written once, with the total bytes read and whether it was cut off.
    """
    method = method.upper()
    record = {"feature": feature, "method": method, "bytes_out": len(body or b"")}
    try:
        target = parse(url)
        record.update(host=target.host, port=target.port, path=target.path.split("?", 1)[0])
        check(policy, method, target, body, consent, feature)
    except EgressDenied as error:
        audit.append(policy.log_path, {**record, "decision": "denied", "reason": str(error)})
        raise
    return _pump(policy, method, target, body, headers, record, timeout, max_bytes, cancel, connect)


def _pump(
    policy: Policy,
    method: str,
    target: Target,
    body: bytes | None,
    headers: Mapping[str, str] | None,
    record: dict,
    timeout: float,
    max_bytes: int,
    cancel: threading.Event | None,
    connect: Callable[[Target, float], http.client.HTTPConnection],
) -> Iterator[bytes]:
    total, cut = 0, False
    conn = connect(target, timeout)
    try:
        conn.request(method, target.path, body=body, headers=dict(headers or {}))
        raw = conn.getresponse()
        record["status"] = raw.status
        if raw.status != 200:
            raise StreamFailed(raw.status)
        reader = raw.read1 if hasattr(raw, "read1") else raw.read
        while True:
            if cancel is not None and cancel.is_set():
                cut = True
                break
            chunk = reader(STREAM_READ)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise EgressDenied(f"stream exceeds {max_bytes} bytes")
            yield chunk
    except Exception as error:
        record.update(decision="allowed", error=type(error).__name__)
        raise
    finally:
        conn.close()
        audit.append(
            policy.log_path,
            {**record, "decision": "allowed", "bytes_in": total, "cancelled": cut},
        )
