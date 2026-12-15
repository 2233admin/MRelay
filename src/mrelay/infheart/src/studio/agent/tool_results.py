"""Stable previews and bounded, session-owned reads of large tool results."""
from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .sessions.session import Session

PREVIEW_CHARS = 8_000
READ_TOOL = "read_tool_result"
READ_SCHEMA = {
    "type": "function",
    "function": {
        "name": READ_TOOL,
        "description": "Read a range of an earlier tool result in this conversation using its preview reference.",
        "parameters": {
            "type": "object",
            "properties": {
                "reference": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0, "description": "Starting character, default 0."},
                "limit": {"type": "integer", "minimum": 1, "maximum": PREVIEW_CHARS},
            },
            "required": ["reference"],
        },
    },
}


def preview_tool_result(name: str, text: str, limit: int = PREVIEW_CHARS) -> tuple[str, str]:
    """Return the reference and the exact model-visible text, including its read instructions."""
    if len(text) <= limit or limit <= 0 or name in ("skill_load", READ_TOOL):
        return "", text
    ref = hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()
    marker = f'\n[Full result: {len(text)} characters. Use {READ_TOOL}(reference="{ref}", offset=0).]\n'
    available = limit - len(marker)
    if available < 4:
        return "", text
    tail = available // 4
    return ref, text[:available - tail] + marker + text[-tail:]


def read_tool_result(session: Session, arguments_json: str) -> str:
    args = json.loads(arguments_json)
    if not isinstance(args, dict) or not isinstance(args.get("reference"), str) or not args["reference"]:
        raise ValueError("Provide the reference from a tool result preview.")
    offset, limit = args.get("offset", 0), args.get("limit", PREVIEW_CHARS)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= PREVIEW_CHARS:
        raise ValueError(f"Use a nonnegative character offset and a limit between 1 and {PREVIEW_CHARS}.")
    text = session.tool_result_source(args["reference"])
    if text is None:
        raise ValueError("This result reference is unavailable in this conversation. Check its original preview.")
    if offset > len(text):
        raise ValueError(f"Offset exceeds the result length of {len(text)} characters.")
    return text[offset:offset + limit]
