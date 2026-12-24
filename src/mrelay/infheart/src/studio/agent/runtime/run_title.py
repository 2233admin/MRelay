"""A run's own title: the request that started it, not the conversation's (its first message).

A conversation that asked for fruit, then furniture, titles the second run "做几个家具", not "做几个水果". A short
"go on" while the task list still has work left ("继续", 继续完成's own message) continues that task and keeps its
title.
"""
from __future__ import annotations

from typing import Iterable

# Longest title kept (characters), and the longest follow-up read as "go on" rather than a new request.
TITLE_MAX = 160
SHORT_FOLLOW_UP = 24
# How a "go on" begins (继续完成's own message among them, in every language it is sent in).
GO_ON = ("继续", "接着", "continue", "go on", "keep going", "finish the rest", "finish the remaining", "続け", "続き",
         "残りの", "계속", "이어서", "남은")


def request_text(messages: Iterable) -> str:
    """The newest user message's words on one line ("" when it has none: an image alone, a tool result)."""
    for message in reversed(list(messages)):
        if getattr(message, "role", "") != "user" or getattr(message, "host_only", False):
            continue
        words = " ".join(str(getattr(block, "text", "") or "") for block in getattr(message, "blocks", ())
                         if type(block).__name__ == "TextBlock")
        words = " ".join(words.split())
        if words:
            return words
    return ""


def goes_on(words: str) -> bool:
    """A short follow-up that asks to go on with the task ("继续", "接着做完", "continue")."""
    words = words.strip().casefold()
    return 0 < len(words) <= SHORT_FOLLOW_UP and words.startswith(GO_ON)


def run_title(messages: Iterable, *, previous: str = "", unfinished: bool = False, fallback: str = "") -> str:
    """The title of the run that starts now. ``previous`` is the last run's title in this conversation and
    ``unfinished`` whether its task list still has work left; ``fallback`` is the conversation's title."""
    words = request_text(messages)
    if previous and unfinished and (goes_on(words) or not words):
        return previous
    title = words or previous or fallback
    return title[:TITLE_MAX] + ("…" if len(title) > TITLE_MAX else "")


__all__ = ["GO_ON", "SHORT_FOLLOW_UP", "TITLE_MAX", "goes_on", "request_text", "run_title"]
