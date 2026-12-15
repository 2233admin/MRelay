"""Transport-owned option IDs stay attached to their originating request."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ...approvals import ApprovalCenter
from .profiles import ANTIGRAVITY_KEY


@dataclass(frozen=True)
class AgentChoice:
    title: str
    details: str
    options: tuple[tuple[str, str, str], ...]
    # Host-written text (title, details, captions) is translated in the agent connection
    # context; otherwise the agent's own text shows as is. ``agent`` fills ``{agent}``.
    host_text: bool = False
    agent: str = ""


@dataclass(frozen=True)
class ChoiceLifetime:
    active: Callable[[], bool]

    def is_set(self) -> bool:
        return not self.active()


def choose(session_id: str, question: AgentChoice, active: Callable[[], bool]) -> str:
    if not question.options or not active():
        return ""
    decision = ApprovalCenter.get_instance().submit(kind="acp_choice", payload=question,
        cancel=ChoiceLifetime(active), timeout=float("inf"), session_id=session_id)
    allowed = {key for key, _name, _kind in question.options}
    return decision.data if active() and decision.data in allowed else ""


# What an agent may do without a card at each of the conversation's permission levels. ACP names
# the kind of every tool call it asks about; Auto lets reads and edits through and asks for
# deleting, running commands and going online; Full Access never asks (like the built-in Agent).
_AUTO_KINDS = frozenset({"read", "search", "think", "edit", "move"})


def automatic_choice(permission: str, plan: bool, kind: str, options: tuple[tuple[str, str, str], ...]) -> str:
    """The option to pick without asking, or "" when the user decides on a card."""
    if plan or not (permission == "full" or (permission == "auto" and kind in _AUTO_KINDS)):
        return ""
    for wanted in ("allow_once", "allow_always"):
        found = next((key for key, _name, option_kind in options if option_kind == wanted), "")
        if found:
            return found
    return ""


def mapped_mode(choices: tuple[str, ...], permission: str, plan: bool, *, agent_key: str = "") -> str:
    """The agent's own mode for the conversation's permission level and Plan, or "" when it has none that fits."""
    if plan:
        order = ("read-only", "plan")
    elif agent_key == ANTIGRAVITY_KEY:
        # Keep native Auto and Accept Edits from approving actions ahead of Genesis.
        order = ("default",)
    elif "default" in choices and "acceptEdits" in choices:
        # Claude's Auto classifies commands before ACP sees them. Accept edits also
        # approves some shell operations, including deletion. Keep Manual for host approvals.
        order = ("bypassPermissions", "default") if permission == "full" else ("default",)
    elif permission == "full":
        order = ("agent-full-access", "workspace-write", "build")
    else:
        order = ("workspace-write", "build")
    return next((value for value in order if value in choices), "")
