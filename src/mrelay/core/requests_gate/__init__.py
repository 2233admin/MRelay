"""requests, with every send checked by the egress policy and logged.

The ported original code imports this package in place of ``requests``. Real ``requests`` does the
transport; ``Session.send`` refuses anything the policy refuses, before a connection is opened.
"""

from __future__ import annotations

from collections.abc import Callable

import requests as _requests
from requests import (  # noqa: F401  re-exported for the ported code
    ConnectionError,
    ConnectTimeout,
    HTTPError,
    PreparedRequest,
    ReadTimeout,
    Request,
    RequestException,
    Response,
    Timeout,
    adapters,
    auth,
    exceptions,
    structures,
    utils,
)

from .. import audit, egress

FEATURE = "infheart.http"

_policy_factory: Callable[[], egress.Policy] | None = None


class GateDenied(_requests.exceptions.ConnectionError):
    pass


def configure(factory: Callable[[], egress.Policy] | None) -> None:
    global _policy_factory
    _policy_factory = factory


def _body(request: PreparedRequest) -> bytes | None:
    body = request.body
    if body is None:
        return None
    if isinstance(body, bytes):
        return body
    if isinstance(body, str):
        return body.encode("utf-8")
    return b"<stream>"


def admit(request: PreparedRequest) -> egress.Policy:
    policy = _policy_factory() if _policy_factory else egress.Policy()
    body = _body(request)
    method = (request.method or "GET").upper()
    record = {"feature": FEATURE, "method": method, "bytes_out": len(body or b"")}
    try:
        target = egress.parse(request.url or "")
        record.update(host=target.host, port=target.port, path=target.path.split("?", 1)[0])
        egress.check(policy, method, target, body, None, feature=FEATURE)
    except egress.EgressDenied as error:
        audit.append(policy.log_path, {**record, "decision": "denied", "reason": str(error)})
        raise GateDenied(str(error), request=request) from error
    audit.append(policy.log_path, {**record, "decision": "allowed"})
    return policy


class Session(_requests.Session):
    """Every hop, redirects included, passes through send() and the policy."""

    def __init__(self):
        super().__init__()
        self.trust_env = False

    def send(self, request, **kwargs):
        admit(request)
        return super().send(request, **kwargs)


def request(method, url, **kwargs):
    with Session() as session:
        return session.request(method=method, url=url, **kwargs)


def get(url, params=None, **kwargs):
    return request("get", url, params=params, **kwargs)


def options(url, **kwargs):
    return request("options", url, **kwargs)


def head(url, **kwargs):
    return request("head", url, **kwargs)


def post(url, data=None, json=None, **kwargs):
    return request("post", url, data=data, json=json, **kwargs)


def put(url, data=None, **kwargs):
    return request("put", url, data=data, **kwargs)


def patch(url, data=None, **kwargs):
    return request("patch", url, data=data, **kwargs)


def delete(url, **kwargs):
    return request("delete", url, **kwargs)


def session():
    return Session()
