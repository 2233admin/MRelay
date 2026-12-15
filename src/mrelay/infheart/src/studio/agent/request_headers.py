"""Custom HTTP headers declared on user model providers.

A provider entry may declare ``extra_headers`` (``{"Name": "value"}``); a model
entry may declare its own ``extra_headers`` that override the provider's by
name, where an empty value removes the provider header for that model. Values
may contain ``{session_id}``, which resolves to an id that stays the same for
every request of one conversation and differs between conversations
(OpenCode Go, for example, routes on ``x-opencode-session``).

Headers the transport owns (authentication, content negotiation, framing) can
never be declared, so a configuration entry cannot break streaming or replace
the provider credential.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping
from urllib.parse import urlsplit

SESSION_PLACEHOLDER = "{session_id}"

# Lower-case names the transport sets itself.
RESERVED_HEADER_NAMES = frozenset({
    "accept",
    "authorization",
    "connection",
    "content-length",
    "content-type",
    "host",
    "transfer-encoding",
})

# Hosts whose gateway requires a per-conversation session header; a provider
# that never declared ``extra_headers`` starts with this default.
_HOST_DEFAULT_HEADERS: tuple[tuple[str, dict[str, str]], ...] = (
    ("opencode.ai", {"x-opencode-session": SESSION_PLACEHOLDER}),
)

_TOKEN = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_VALUE = re.compile(r"^[\x20-\x7e\t]*$")
_CONVERSATION_NAMESPACE = uuid.UUID("6f1f4f53-3c55-4c39-9d3e-6a1a0f2b8a71")


class HeaderConfigError(ValueError):
    """A declared header name or value cannot be sent."""


def header_problem(name: str, value: str) -> str:
    """Why ``name: value`` cannot be declared; empty when it can."""
    if not _TOKEN.match(name):
        return f"Header name '{name}' may only contain letters, digits and - _ . ! # $ % & ' * + ^ ` | ~"
    if name.lower() in RESERVED_HEADER_NAMES:
        return f"Header '{name}' is managed by the add-on and cannot be customized"
    if not _VALUE.match(value):
        return f"Header '{name}' value may only contain printable ASCII characters"
    return ""


def validate_header_entries(entries: Mapping[str, str], *, allow_empty_values: bool) -> dict[str, str]:
    """Normalized entries for saving; raises ``HeaderConfigError`` on the first bad one."""
    result: dict[str, str] = {}
    seen: set[str] = set()
    for raw_name, raw_value in entries.items():
        name, value = str(raw_name).strip(), str(raw_value).strip()
        if not name:
            continue
        problem = header_problem(name, value)
        if problem:
            raise HeaderConfigError(problem)
        if name.lower() in seen:
            raise HeaderConfigError(f"Header '{name}' is declared more than once")
        if not value and not allow_empty_values:
            continue
        seen.add(name.lower())
        result[name] = value
    return result


def _usable_entries(raw: dict | None) -> dict[str, str]:
    """Entries from a loaded config, silently dropping ones that cannot be sent."""
    if not isinstance(raw, dict):
        return {}
    result: dict[str, str] = {}
    for raw_name, raw_value in raw.items():
        if not isinstance(raw_name, str) or not isinstance(raw_value, str):
            continue
        name, value = raw_name.strip(), raw_value.strip()
        if name and not header_problem(name, value):
            result[name] = value
    return result


def default_provider_headers(base_url: str) -> dict[str, str]:
    """Headers a provider at ``base_url`` starts with before it declares any."""
    host = (urlsplit(str(base_url).strip()).hostname or "").lower()
    for domain, headers in _HOST_DEFAULT_HEADERS:
        if host == domain or host.endswith("." + domain):
            return dict(headers)
    return {}


def provider_headers(provider: dict) -> dict[str, str]:
    """The provider-level headers in effect, including the host default."""
    if "extra_headers" in provider:
        return {name: value for name, value in _usable_entries(provider["extra_headers"]).items() if value}
    return default_provider_headers(str(provider.get("base_url", "")))


def model_headers(provider: dict, model: dict) -> dict[str, str]:
    """Provider headers with the model's overrides applied (empty value removes)."""
    merged = provider_headers(provider)
    for name, value in _usable_entries(model.get("extra_headers")).items():
        for existing in [key for key in merged if key.lower() == name.lower()]:
            del merged[existing]
        if value:
            merged[name] = value
    return merged


def conversation_header_id(conversation_key: str) -> str:
    """Stable opaque id for one conversation; a fresh id when there is none."""
    key = str(conversation_key or "").strip()
    return str(uuid.uuid5(_CONVERSATION_NAMESPACE, key) if key else uuid.uuid4())


def resolve_request_headers(headers: Mapping[str, str], conversation_key: str) -> dict[str, str]:
    """Headers to send for one request of the conversation ``conversation_key``."""
    if not headers:
        return {}
    session_id = ""
    resolved: dict[str, str] = {}
    for name, value in headers.items():
        if SESSION_PLACEHOLDER in value:
            session_id = session_id or conversation_header_id(conversation_key)
            value = value.replace(SESSION_PLACEHOLDER, session_id)
        resolved[name] = value
    return resolved
