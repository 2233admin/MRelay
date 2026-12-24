"""Merge ACP load history without resending prompts or replaying tool effects."""
from __future__ import annotations

from pathlib import Path

from ..transcript import FileBlock, ImageBlock, Message, PlanBlock, QuestionBlock, TextBlock, ToolCallBlock, Transcript
from .events import SCENE_CONTEXT, THEME_CONTEXT, TRAINING_CONTEXT, TurnView, attachment_reference, strip_context


def _prompt_text(message: Message) -> str:
    return "".join(block.text for block in message.blocks if isinstance(block, TextBlock)).strip()


def _matches_prompt(message: Message, replayed: str) -> bool:
    if _prompt_text(message) == replayed:
        return True
    # Codex renders ACP resource_link blocks as Markdown during session/load.
    # Match only links to files actually carried by this local message.
    for block in reversed(message.blocks):
        if isinstance(block, FileBlock) and Path(block.path).is_absolute():
            path = Path(block.path)
            link = f"[@{block.name or path.name}]({path.as_uri()})"
            replayed = replayed.removesuffix(link).rstrip()
    for block in reversed(message.blocks):
        if isinstance(block, (FileBlock, ImageBlock)) and block.attachment_id:
            replayed = replayed.removesuffix(attachment_reference(block)).rstrip()
    model_text = "".join(block.model_text if block.model_text is not None else block.text
                         for block in message.blocks if isinstance(block, TextBlock))
    return model_text.strip() == replayed


class HistoryReplay:
    def __init__(self, name: str, image_dir: Path | None = None) -> None:
        self.history = Transcript()
        self.name = name
        self.image_dir = image_dir
        self.user: Message | None = None
        self.turn: TurnView | None = None

    def update(self, event: dict) -> None:
        kind = event.get("sessionUpdate")
        if kind == "user_message_chunk":
            if self.user is None or (self.turn is not None and self.turn.message is not None):
                self.user = self.history.add_message("user")
                self.turn = TurnView(self.history, self.name, self.image_dir)
            content = event.get("content") or {}
            if content.get("type") == "text":
                text = str(content.get("text") or "")
                if text:
                    self.user.blocks.append(TextBlock(text=text))
        elif self.turn is not None:
            self.turn.update(event)

    def merge(self, history: Transcript, pending: Message | None) -> None:
        """The newly submitted prompt is local until session/prompt is sent.

        Match preceding turns in sequence. Keep local user identities, rich
        references and message anchors, including locally rejected attempts.
        """
        with history.lock:
            index = (len(history.messages) if pending is None else
                     next(i for i, item in enumerate(history.messages) if item is pending))
            previous = list(history.messages[:index])
            cursor = 0
            for message in self.history.messages:
                if message.role == "user":
                    text = strip_context(_prompt_text(message))
                    for hint in (SCENE_CONTEXT, TRAINING_CONTEXT, THEME_CONTEXT):
                        # A peer can replay the assistant-only context in several text chunks.
                        if text.endswith(hint):
                            text = text.removesuffix(hint).rstrip()
                            message.blocks = [TextBlock(text=text)] if text else []
                            break
                    match = next((i for i in range(cursor, len(previous))
                                  if previous[i].role == "user" and _matches_prompt(previous[i], text)), None)
                    if match is None:
                        previous.insert(cursor, message)
                    else:
                        cursor = match
                    cursor += 1
                elif cursor < len(previous) and previous[cursor].role == "assistant":
                    existing = previous[cursor]
                    if message.blocks:
                        paths = {b.path for b in message.blocks if isinstance(b, (ImageBlock, FileBlock))}
                        local_media = [b for b in existing.blocks if isinstance(b, (ImageBlock, FileBlock))
                                       and b.path not in paths]
                        merged = list(message.blocks)
                        for i, block in enumerate(existing.blocks):
                            if (isinstance(block, QuestionBlock) or (isinstance(block, ToolCallBlock) and block.output_assets)
                                    or (isinstance(block, PlanBlock) and block.tool_name == "training_plan")):
                                merged.insert(i, block)
                        existing.blocks = [*merged, *local_media]
                    cursor += 1
                else:
                    previous.insert(cursor, message)
                    cursor += 1
            history.messages[:index] = previous
            history.touch()
