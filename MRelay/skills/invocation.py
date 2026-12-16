# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/studio/agent/skills/invocation.py
# MRelay 2026-12-14: Vendor module moved under MRelay.skills
"""Host-side parsing for explicit ``/skill-name`` and ``$skill-name`` calls."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import SkillDefinition, SkillResolutionError
from .registry import SkillRegistry


_EXPLICIT_SKILL_RE = re.compile(
    r"^(?P<marker>[/\$])"
    r"(?P<name>[a-z0-9]+(?:-[a-z0-9]+)*(?:/[a-z0-9]+(?:-[a-z0-9]+)*)?)"
    r"(?=$|\s)"
)


@dataclass(frozen=True)
class ExplicitSkillInvocation:
    definition: SkillDefinition
    marker: str
    remaining_text: str

    @property
    def model_text(self) -> str:
        return self.remaining_text or (
            f"Use the explicitly activated Skill '{self.definition.identifier}'."
        )


def parse_explicit_skill_invocation(
    text: str,
    registry: SkillRegistry,
) -> ExplicitSkillInvocation | None:
    """Resolve a leading marker only when it names an enabled, unambiguous Skill."""

    match = _EXPLICIT_SKILL_RE.match(str(text))
    if match is None:
        return None
    try:
        definition = registry.resolve(match.group("name"))
    except SkillResolutionError:
        return None
    if not definition.extra_fields.get("user-invocable", True):
        return None
    return ExplicitSkillInvocation(
        definition=definition,
        marker=match.group("marker"),
        remaining_text=str(text)[match.end() :].lstrip(),
    )


__all__ = ["ExplicitSkillInvocation", "parse_explicit_skill_invocation"]
