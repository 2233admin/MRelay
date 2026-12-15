"""Translate public ACP session updates to the same blocks that Genesis renders."""
from __future__ import annotations

import base64
import difflib
import json
import mimetypes
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ..provider_images import save_provider_images
from ..outcomes import publish_output_assets
from ..transcript import FileBlock, ImageBlock, Message, PlanBlock, ReasoningBlock, TextBlock, ToolCallBlock, Transcript
from ..usage import TokenUsage

if TYPE_CHECKING:
    from ..sessions import Session

SCENE_CONTEXT = ("This conversation is inside Blender. For requests about the scene, inspect the live project "
                 "using get_objects_summary from the blender_scene MCP server. If tools are grouped in a "
                 "catalog, use the agent's catalog to call it. If the scene tools are "
                 "unavailable, tell the user. Do not probe local ports or search the filesystem for Blender.")
TRAINING_CONTEXT = ("Use only the offered training tools for the owned Blender practice scene. Inspect it with "
                    "training_inspect_scene. When planning, finish with a written proposal for the learner's review.")
THEME_CONTEXT = ("This Blender chat is bound to one theme collection. Start with get_theme_collection, "
                 "then use the tools offered for the current planning or production stage.")


# Conversation settings and missed turns travel in one tagged text block ahead of the user's words,
# so a replayed history can drop it again and match the prompt the user wrote.
_CONTEXT_OPEN = "<infheartos-context>"
_CONTEXT_CLOSE = "</infheartos-context>"
_CONTEXT_SPAN = re.compile(re.escape(_CONTEXT_OPEN) + r".*?" + re.escape(_CONTEXT_CLOSE), re.DOTALL)


def context_block(text: str) -> dict:
    """An assistant-only prompt block carrying ``text`` for this turn."""
    return {"type": "text", "text": f"{_CONTEXT_OPEN}\n{text}\n{_CONTEXT_CLOSE}",
            "annotations": {"audience": ["assistant"]}}


def strip_context(text: str) -> str:
    """``text`` without the context blocks the host added."""
    return _CONTEXT_SPAN.sub("", text).strip() if _CONTEXT_OPEN in text else text


def present_training_plan(session: Session, source: Message) -> bool:
    """Create a host review only from this completed training turn, under the transcript lock."""
    for message in reversed(session.transcript.messages):
        if message is source:
            break
        if message.role != "assistant":
            continue
        text = "\n\n".join(b.text for b in message.blocks if isinstance(b, TextBlock) and b.text.strip())
        if not text:
            text = "\n".join(b.content for b in message.blocks if isinstance(b, PlanBlock) and b.tool_name == "acp_plan")
        if text.strip():
            message.blocks.append(PlanBlock(call_id=source.message_id, tool_name="training_plan",
                                            title=session.title, content=text.strip()))
            return True
    return False

_STATUSES = {"pending": "pending", "in_progress": "running", "completed": "success", "failed": "error"}
_MAX_IMAGE = 12 * 1024 * 1024


class OutputStreamTiming:
    """Measure the text delivered between successive output chunks in each generation segment."""

    def __init__(self) -> None:
        self.previous: float | None = None
        self.first: float | None = None
        self.seconds = 0.0
        self.ascii_chars = 0
        self.other_chars = 0
        self.initial_ascii = 0
        self.initial_other = 0

    def observe(self, update: dict, now: float) -> None:
        kind = update.get("sessionUpdate")
        if kind in ("tool_call", "tool_call_update"):
            self.previous = None
        elif kind in ("agent_message_chunk", "agent_thought_chunk"):
            content = update.get("content") or {}
            text = content.get("text")
            if content.get("type") != "text" or not isinstance(text, str) or not text:
                return
            ascii_chars = len(text) if text.isascii() else len(text.encode("ascii", "ignore"))
            other_chars = len(text) - ascii_chars
            if self.previous is not None:
                self.seconds += max(0.0, now - self.previous)
                self.ascii_chars += ascii_chars
                self.other_chars += other_chars
            else:
                self.initial_ascii += ascii_chars
                self.initial_other += other_chars
                if self.first is None:
                    self.first = now
            self.previous = now

    @property
    def tokens(self) -> int:
        # Same character heuristic as context_budget. Count across chunks so
        # transport fragmentation does not add one token per packet.
        return self.ascii_chars // 4 + self.other_chars

    @property
    def rate(self) -> float | None:
        return self.tokens / self.seconds if self.seconds >= .15 and self.tokens else None

    @property
    def visible_tokens(self) -> int:
        return (self.ascii_chars + self.initial_ascii) // 4 + self.other_chars + self.initial_other


def prompt_usage(raw: dict) -> TokenUsage:
    usage = TokenUsage.from_dict({"input": raw.get("inputTokens"), "output": raw.get("outputTokens"),
                                  "total": raw.get("totalTokens"), "cache_read": raw.get("cachedReadTokens"),
                                  "cache_write": raw.get("cachedWriteTokens"), "reasoning": raw.get("thoughtTokens")})
    # Codex reports uncached input separately. Other peers include cache in input.
    # Only combine the counts when the reported total confirms the split.
    cached = (usage.cache_read or 0) + (usage.cache_write or 0)
    if (cached and usage.input is not None and usage.output is not None
            and usage.total == usage.input + cached + usage.output):
        return replace(usage, input=usage.input + cached)
    return usage


def vision_copy(path: Path) -> Path:
    """The image an external Agent gets: PNG or JPEG, at most 2048 px and about 5 MB (a big reference is shrunk
    instead of refused; WebP goes to PNG); the original when it cannot be converted."""
    try:
        from ...core.media_normalize import prepare_vision_image

        normalized = prepare_vision_image(path)
    except Exception:  # noqa: BLE001 - an unconvertible image is sent as it is
        return path
    return normalized.path if normalized.success and normalized.path is not None else path


# An external agent's plan entry status as a task-list status; anything else is still to do.
PLAN_STATUSES = {"pending": "pending", "in_progress": "in_progress", "completed": "completed"}


def plan_todos(entries: list, source: str) -> list[dict]:
    """An external agent's plan as the conversation's task list: one item per entry, in order, named ``source``
    ("Codex"). ACP sends the whole plan each time, so an entry's place is its id."""
    todos = []
    for index, row in enumerate(entries or (), 1):
        if not isinstance(row, dict):
            continue
        content = " ".join(str(row.get("content", "") or "").split())
        if content:
            todos.append({"id": f"acp-{index}", "content": content,
                          "status": PLAN_STATUSES.get(str(row.get("status", "")), "pending"), "source": source})
    return todos


# What a step the agent never reported back on says once its turn ended.
AGENT_ENDED_STEP = "The agent ended its turn before this step reported back"


def settle_unchecked_plan(session) -> bool:
    """The agent ended its turn: its plan's items still open become "unconfirmed" (maybe done, maybe not; the user
    says). True while any is unconfirmed. Call under the transcript lock."""
    todos = [dict(item) for item in session.todos]
    changed = False
    for item in todos:
        if item.get("source") and item.get("status") in ("pending", "in_progress"):
            item["status"] = "unconfirmed"
            changed = True
    if changed:
        from ..visibility.quest import QUEST

        session.todos = todos
        QUEST.todos_changed(session.id, todos)
        session.mark_updated()
    return any(item.get("source") and item.get("status") == "unconfirmed" for item in todos)


def has_unconfirmed(session) -> bool:
    return any(item.get("status") == "unconfirmed" for item in session.todos)


def attachment_reference(item: FileBlock | ImageBlock) -> str:
    return f"Blender attachment {item.name}: attachment://{item.attachment_id}"


def prompt_blocks(message: Message, capabilities: dict) -> list[dict]:
    blocks = []
    references = []
    for item in message.blocks:
        if isinstance(item, TextBlock):
            blocks.append({"type": "text", "text": item.model_text if item.model_text is not None else item.text})
        elif isinstance(item, ImageBlock):
            if not capabilities.get("image"):
                raise ValueError("This external Agent does not support image input.")
            path = vision_copy(Path(item.path))
            if path.stat().st_size > _MAX_IMAGE:
                raise ValueError(f"Image exceeds 12 MiB: {item.name}")
            blocks.append({"type": "image", "mimeType": mimetypes.guess_type(path.name)[0] or "image/png",
                           "data": base64.b64encode(path.read_bytes()).decode("ascii")})
        elif isinstance(item, FileBlock):
            path = Path(item.path).resolve(strict=True)
            blocks.append({"type": "resource_link", "uri": path.as_uri(), "name": item.name or path.name})
        if isinstance(item, (ImageBlock, FileBlock)) and item.attachment_id:
            references.append(item)
    text_blocks = [block for block in blocks if block["type"] == "text"]
    text = "\n".join(block["text"] for block in text_blocks)
    missing = [attachment_reference(item) for item in references if "attachment://" + item.attachment_id not in text]
    if missing:
        # Some agents forward separate text chunks as separate messages. Keep
        # the references with the instruction that needs them, including on replay.
        manifest = "\n".join(missing)
        if text_blocks:
            text_blocks[-1]["text"] = (text_blocks[-1]["text"] + "\n\n" + manifest).strip()
        else:
            blocks.insert(0, {"type": "text", "text": manifest})
    return blocks


def display_value(value: dict | list | str | int | float | bool | None) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


def _content_text(content: dict) -> str:
    if content.get("type") == "resource":
        content = content.get("resource") or {}
    return str(content.get("text") or content.get("uri") or content.get("name") or "")


def tool_content(items: list[dict]) -> str:
    parts: list[str] = []
    for item in items:
        if item.get("type") == "diff":
            path = str(item.get("path") or "")
            before = str(item.get("oldText") or "").splitlines()
            after = str(item.get("newText") or "").splitlines()
            patch = "\n".join(difflib.unified_diff(before, after, fromfile=path, tofile=path, lineterm=""))
            parts.append(patch or path)
        elif item.get("type") == "content":
            content = item.get("content") or {}
            parts.append(_content_text(content))
        elif item.get("type") == "terminal":
            parts.append(str(item.get("terminalId") or ""))
    return "\n".join(part for part in parts if part)


class TurnView:
    def __init__(self, transcript: Transcript, name: str, image_dir: Path | None = None,
                 source: Message | None = None, on_plan: Callable[[list[dict]], None] | None = None) -> None:
        self.transcript = transcript
        self.name = name
        # Called (under the transcript lock) with the plan as a task list each time the agent sends it.
        self.on_plan = on_plan
        self.image_dir = image_dir
        self.source = source
        self.message: Message | None = None
        self.tools: dict[str, ToolCallBlock] = {}
        self.plan: PlanBlock | None = None

    def _image(self, content: dict) -> ImageBlock | TextBlock:
        encoded = content.get("data")
        if isinstance(encoded, str) and self.image_dir is not None:
            saved, warnings = save_provider_images(self.image_dir, [("ACP", encoded)])
            if saved:
                return ImageBlock(path=saved[0].path, name=Path(saved[0].path).name)
            if warnings:
                return TextBlock(text=warnings[0])
        return TextBlock(text="[image]")

    def assistant(self) -> Message:
        if self.message is None:
            with self.transcript.lock:
                history = self.transcript.messages
                self.message = self.transcript.add_message("assistant", speaker={"name": self.name, "agent_name": self.name})
                if self.source is not None and len(history) >= 2 and history[-2] is not self.source:
                    # A submitted job can return after cancellation and a subsequent user prompt.
                    start = next((i + 1 for i, row in enumerate(history) if row is self.source), len(history))
                    following = next((i for i in range(start, len(history)) if history[i].role == "user"), None)
                    if following is not None:
                        history.insert(following, history.pop())
        return self.message

    def generation_assets(self, session: Session, name: str, assets: list[dict]) -> None:
        # The MCP result has a trusted task identity. The ACP tool event may be an
        # agent-owned wrapper and does not carry a matching MCP invocation ID.
        task_id = str(assets[0]["task_id"])
        receipt = ToolCallBlock(call_id="blender-output-" + task_id, tool_name=name, status="success",
                                finished_at=time.time())
        with self.transcript.lock:
            if publish_output_assets(session, receipt, assets):
                if receipt.output_assets:
                    self.assistant().blocks.append(receipt)
                session.mark_updated()
                self.transcript.touch()

    def update(self, event: dict) -> None:
        kind = event.get("sessionUpdate")
        with self.transcript.lock:
            if kind in ("agent_message_chunk", "agent_thought_chunk"):
                content = event.get("content") or {}
                blocks = self.assistant().blocks
                if content.get("type") == "image":
                    blocks.append(self._image(content))
                    self.transcript.touch()
                    return
                cls = TextBlock if kind == "agent_message_chunk" else ReasoningBlock
                if not blocks or not isinstance(blocks[-1], cls):
                    if blocks and isinstance(blocks[-1], ReasoningBlock):
                        blocks[-1].finished_at = time.time()
                    blocks.append(cls())
                blocks[-1].text += _content_text(content) or ("" if content.get("type") == "text"
                                                             else f"[{content.get('mimeType') or content.get('type')}]")
            elif kind in ("tool_call", "tool_call_update"):
                self._tool(event)
            elif kind == "plan":
                entries = event.get("entries") or []
                if self.plan is None:
                    self.plan = PlanBlock(tool_name="acp_plan", title=self.name)
                    self.assistant().blocks.append(self.plan)
                self.plan.status = "completed" if entries and all(row.get("status") == "completed" for row in entries) else "running"
                self.plan.content = "\n".join(f"- [{'x' if row.get('status') == 'completed' else ' '}] {row.get('content', '')}"
                                              for row in entries)
                if self.on_plan is not None:
                    self.on_plan(plan_todos(entries, self.name))
            else:
                return
            self.transcript.touch()

    def _tool(self, event: dict) -> None:
        identifier = str(event.get("toolCallId") or "")
        if not identifier:
            return
        block = self.tools.get(identifier)
        if block is None:
            block = ToolCallBlock(call_id=identifier, tool_name=str(event.get("title") or identifier))
            self.tools[identifier] = block
            self.assistant().blocks.append(block)
        if event.get("title"):
            block.tool_name = str(event["title"])
        if "rawInput" in event:
            block.arguments = display_value(event["rawInput"])
        if "content" in event or "rawOutput" in event:
            items = event.get("content") or []
            rendered = tool_content(items)
            for item in items:
                content = item.get("content") or {}
                if content.get("type") == "image":
                    image = self._image(content)
                    if isinstance(image, ImageBlock) and image.path not in block.image_paths:
                        block.image_paths.append(image.path)
                    elif isinstance(image, TextBlock):
                        rendered = "\n".join(filter(None, (rendered, image.text)))
            block.replace_result(rendered if rendered or block.image_paths else display_value(event.get("rawOutput", "")))
        block.status = _STATUSES.get(event.get("status"), block.status)
        if block.status in {"success", "error"}:
            block.finished_at = time.time()
