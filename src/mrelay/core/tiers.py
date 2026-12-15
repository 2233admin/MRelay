"""Permission tiers for non-human actors. Pure: the registry asks, the host supplies the tier."""

from __future__ import annotations

TIERS = ("需确认", "自动执行", "完全访问")
DEFAULT_TIER = "需确认"
EFFECTS = ("readonly", "undoable", "writes_files", "merges", "destructive")

ALLOW = "allow"
PENDING = "pending"
DENY = "deny"


def decide(tier: str, effect: str, sandboxed: bool) -> str:
    """ALLOW runs now; PENDING waits for a human (recorded in runs.jsonl); DENY refuses outright."""
    if tier not in TIERS or effect not in EFFECTS:
        return DENY
    if effect == "readonly":
        return ALLOW
    if effect in ("undoable", "writes_files"):
        if tier == "需确认" and not sandboxed:
            return DENY
        return ALLOW
    if effect == "merges":
        return PENDING if tier == "需确认" else ALLOW
    return ALLOW if tier == "完全访问" else PENDING
