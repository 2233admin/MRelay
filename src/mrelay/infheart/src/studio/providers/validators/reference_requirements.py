"""What the selected video model accepts as multi-source ("all-round") references.

Counts and flags come from the ``multi_source_media`` parameter (already merged
with the backend catalog); per-file rules come from the model's validators, so
the Hover describes exactly what submission enforces.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from .base import ModelValidator, ReferenceFacts, ReferenceRule
from .registry import ModelValidatorRegistry
from .sd2_media_validator import rule_number
from ...core.asset_list import MediaType

if TYPE_CHECKING:
    from ...config.model_config import ModelConfig


MULTI_SOURCE_PARAM = "multi_source_media"
REFERENCE_MEDIA_TYPES = (MediaType.IMAGE, MediaType.VIDEO, MediaType.AUDIO)


@dataclass(frozen=True)
class MediaRequirement:
    media_type: MediaType
    limit: int | None
    rules: tuple[ReferenceRule, ...]


@dataclass(frozen=True)
class ReferenceRequirements:
    total_limit: int | None
    accepted: tuple[MediaRequirement, ...]
    unsupported: tuple[MediaType, ...]
    notes: tuple[ReferenceRule, ...]
    # The audio note when audio may not stand alone; a reference set of audio only breaks it.
    audio_companion_note: ReferenceRule | None = None


class RequirementKind(Enum):
    TOTAL = "total"
    COUNT = "count"
    UNSUPPORTED = "unsupported"
    RULE = "rule"
    NOTE = "note"


@dataclass(frozen=True)
class RequirementKey:
    """One line of the requirements Hover: the total count, a type's count or support, a type rule, or a note."""

    kind: RequirementKind
    media_type: MediaType | None = None
    rule: ReferenceRule | None = None


@dataclass(frozen=True)
class ReferenceCheck:
    """Which requirement lines the current references break, overall and per reference."""

    violated: frozenset[RequirementKey] = frozenset()
    issues: tuple[tuple[RequirementKey, ...], ...] = ()

    def issues_at(self, index: int) -> tuple[RequirementKey, ...]:
        return self.issues[index] if 0 <= index < len(self.issues) else ()


EMPTY_REFERENCE_CHECK = ReferenceCheck()
# Float tolerance for summed clip durations, so 3 x 5 s still fits a 15 s total.
_DURATION_EPSILON = 1e-6


def _as_limit(value: int | float | str | None) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def multi_source_requirements(model_config: ModelConfig | None) -> ReferenceRequirements | None:
    """Describe the model's multi-source reference limits, or ``None`` when it takes none."""
    if model_config is None:
        return None
    definition = model_config.get_parameter(MULTI_SOURCE_PARAM)
    if not definition:
        return None
    total_limit = _as_limit(definition.get("limit"))
    accept = definition.get("accept") or [media.value for media in REFERENCE_MEDIA_TYPES]
    type_limits = definition.get("type_limits")
    type_limits = type_limits if isinstance(type_limits, dict) else {}
    validators = reference_validators(model_config)

    accepted: list[MediaRequirement] = []
    unsupported: list[MediaType] = []
    for media_type in REFERENCE_MEDIA_TYPES:
        limit = _as_limit(type_limits.get(media_type.value))
        if limit is None:
            limit = total_limit
        if media_type.value not in accept or limit == 0:
            unsupported.append(media_type)
            continue
        rules = tuple(rule for validator in validators for rule in validator.reference_rules(media_type))
        accepted.append(MediaRequirement(media_type, limit, rules))

    notes: list[ReferenceRule] = []
    budget = _as_limit(definition.get("total_size_limit_bytes"))
    if budget and any(item.media_type == MediaType.IMAGE for item in accepted):
        notes.append(ReferenceRule.of("All images together smaller than {size} MB",
                                      size=rule_number(round(budget / (1024 * 1024), 2))))
    companion_note: ReferenceRule | None = None
    if any(item.media_type == MediaType.AUDIO for item in accepted):
        if definition.get("audio_only") is True:
            notes.append(ReferenceRule.of("Audio can be used on its own"))
        else:
            companion_note = ReferenceRule.of("Audio must be used with at least one image or video")
            notes.append(companion_note)
    if definition.get("text_only") is False:
        notes.append(ReferenceRule.of("At least one reference is required on this channel"))
    return ReferenceRequirements(total_limit, tuple(accepted), tuple(unsupported), tuple(notes), companion_note)


def reference_validators(model_config: ModelConfig) -> list[ModelValidator]:
    return [ModelValidatorRegistry.get(name) for name in model_config.validators or []
            if ModelValidatorRegistry.has_validator(name)]


def check_references(
    requirements: ReferenceRequirements,
    validators: Sequence[ModelValidator],
    references: Sequence[ReferenceFacts],
) -> ReferenceCheck:
    """Match each reference, in panel order, against the requirement lines it breaks.

    Count and total-duration limits flag the references from the first one
    past the limit, so the badge sits on what would have to go.
    """
    accepted = {item.media_type: item for item in requirements.accepted}
    budgets: dict[MediaType, tuple[ReferenceRule, float]] = {}
    for media_type in accepted:
        for validator in validators:
            budget = validator.reference_duration_budget(media_type)
            if budget is not None:
                budgets[media_type] = budget
                break
    issues: list[list[RequirementKey]] = [[] for _ in references]
    seen: dict[MediaType, int] = {}
    durations: dict[MediaType, float] = {}

    def flag(index: int, key: RequirementKey) -> None:
        if key not in issues[index]:
            issues[index].append(key)

    for index, facts in enumerate(references):
        media_type = facts.media_type
        if requirements.total_limit is not None and index >= requirements.total_limit:
            flag(index, RequirementKey(RequirementKind.TOTAL))
        item = accepted.get(media_type)
        if item is None:
            flag(index, RequirementKey(RequirementKind.UNSUPPORTED, media_type))
            continue
        position = seen.get(media_type, 0)
        seen[media_type] = position + 1
        if item.limit is not None and position >= item.limit:
            flag(index, RequirementKey(RequirementKind.COUNT, media_type))
        for validator in validators:
            for rule in validator.reference_issues(facts):
                if rule in item.rules:
                    flag(index, RequirementKey(RequirementKind.RULE, media_type, rule))
        budget = budgets.get(media_type)
        duration = facts.duration() if budget is not None else None
        if budget is not None and duration is not None:
            durations[media_type] = durations.get(media_type, 0.0) + duration
            rule, limit = budget
            if durations[media_type] > limit + _DURATION_EPSILON and rule in item.rules:
                flag(index, RequirementKey(RequirementKind.RULE, media_type, rule))

    note = requirements.audio_companion_note
    if note is not None and references and all(facts.media_type == MediaType.AUDIO for facts in references):
        for index in range(len(references)):
            flag(index, RequirementKey(RequirementKind.NOTE, rule=note))

    frozen = tuple(tuple(keys) for keys in issues)
    return ReferenceCheck(frozenset(key for keys in frozen for key in keys), frozen)
