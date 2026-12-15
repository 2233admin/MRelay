"""What one model hands the next when a conversation changes models.

A conversation keeps one transcript. Each executor (the built-in Agent under ``""``, an
external agent under its profile key) remembers the last message it saw. Its next turn
starts with the messages it missed, written out as text: tool calls become one line each
and are never replayed as calls. Pure Python, no Blender.
"""
from __future__ import annotations

from ..transcript import ErrorBlock, FileBlock, ImageBlock, Message, PlanBlock, QuestionBlock, TextBlock, ToolCallBlock

# The handed-over text keeps its latest part when it grows past this many characters.
HANDOFF_LIMIT = 24000
_TOOL_RESULT_CHARS = 240
_HEADER = ("Earlier in this InfHeartOS conversation another model handled the turns below. "
           "They are context, not new requests; the user's new message follows.")
_OMITTED = "(earlier turns omitted)"


def unseen(messages: list[Message], last_seen: str, pending: Message | None = None) -> list[Message]:
    """The messages after ``last_seen`` and before ``pending``.

    An empty ``last_seen`` means the executor saw nothing yet. A ``last_seen`` that is no longer
    in the transcript (a rewritten history) hands nothing over rather than everything again.
    """
    end = len(messages)
    if pending is not None:
        end = next((index for index, item in enumerate(messages) if item is pending), end)
    start = 0
    if last_seen:
        found = next((index for index, item in enumerate(messages[:end]) if item.message_id == last_seen), None)
        if found is None:
            return []
        start = found + 1
    return [item for item in messages[start:end] if item.role in {"user", "assistant"} and not item.host_only]


def _speaker(message: Message) -> str:
    if message.role == "user":
        return "User"
    name = str(message.speaker.get("name") or "").strip()
    return f"Assistant ({name})" if name else "Assistant"


def _one_line(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _block_lines(block: object) -> list[str]:
    if isinstance(block, TextBlock):
        text = (block.model_text if block.model_text is not None else block.text).strip()
        return [text] if text else []
    if isinstance(block, (ImageBlock, FileBlock)):
        return [f"[attached: {block.name or block.path}]"]
    if isinstance(block, ToolCallBlock):
        result = block.result_preview or block.result
        line = f"- tool {block.tool_name} ({block.status})"
        return [line + (": " + _one_line(result, _TOOL_RESULT_CHARS) if result else "")]
    if isinstance(block, QuestionBlock):
        asked = "; ".join(str(item.get("question") or "") for item in block.questions)
        return [f"- asked the user: {_one_line(asked, _TOOL_RESULT_CHARS)}"] if asked else []
    if isinstance(block, PlanBlock):
        return [f"- plan \"{block.title}\" ({block.status})"]
    if isinstance(block, ErrorBlock):
        return [f"- error: {_one_line(block.message, _TOOL_RESULT_CHARS)}"]
    return []


def render(messages: list[Message], limit: int = HANDOFF_LIMIT) -> str:
    """The missed turns as one text block, or "" when there is nothing to hand over."""
    parts = []
    for message in messages:
        lines = [line for block in message.blocks for line in _block_lines(block)]
        if lines:
            parts.append(_speaker(message) + ":\n" + "\n".join(lines))
    if not parts:
        return ""
    body = "\n\n".join(parts)
    if len(body) > limit:
        body = _OMITTED + "\n…" + body[len(body) - limit:]
    return _HEADER + "\n\n" + body
