"""User-facing text of the multi-source reference limits and of the limits a reference breaks.

The header Hover lists every requirement line and marks the broken ones red;
a thumbnail's "!" Hover lists only the lines that reference breaks. Both read
the same lines, so the two always agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..core.asset_list import MediaType
from ..providers.validators.base import ReferenceRule
from ..providers.validators.reference_requirements import (
    ReferenceCheck,
    ReferenceRequirements,
    RequirementKey,
    RequirementKind,
    multi_source_requirements,
)
from ...i18n import _T

if TYPE_CHECKING:
    from ..config.model_config import ModelConfig


_REFERENCE_MEDIA_LABELS: dict[MediaType, tuple[str, str, str]] = {
    MediaType.IMAGE: ("Images: up to {count}", "Images: supported", "Images: not supported"),
    MediaType.VIDEO: ("Videos: up to {count}", "Videos: supported", "Videos: not supported"),
    MediaType.AUDIO: ("Audio: up to {count}", "Audio: supported", "Audio: not supported"),
}
_RULE_INDENT = "    · "
_ISSUE_BULLET = "· "


@dataclass(frozen=True)
class LimitsText:
    """Hover text whose first line is the title, plus the body lines (after the title) to show red."""

    text: str
    danger_lines: frozenset[int] = frozenset()


def _rule_text(rule: ReferenceRule) -> str:
    return _T(rule.message).format(**dict(rule.values))


def _requirement_lines(requirements: ReferenceRequirements) -> list[tuple[RequirementKey, str]]:
    lines: list[tuple[RequirementKey, str]] = []
    if requirements.total_limit is not None:
        lines.append((RequirementKey(RequirementKind.TOTAL),
                      _T("Up to {count} references in total").format(count=requirements.total_limit)))
    for item in requirements.accepted:
        counted, uncounted, _unsupported = _REFERENCE_MEDIA_LABELS[item.media_type]
        count_text = _T(counted).format(count=item.limit) if item.limit is not None else _T(uncounted)
        lines.append((RequirementKey(RequirementKind.COUNT, item.media_type), count_text))
        lines.extend((RequirementKey(RequirementKind.RULE, item.media_type, rule), _RULE_INDENT + _rule_text(rule))
                     for rule in item.rules)
    lines.extend((RequirementKey(RequirementKind.UNSUPPORTED, media_type), _T(_REFERENCE_MEDIA_LABELS[media_type][2]))
                 for media_type in requirements.unsupported)
    lines.extend((RequirementKey(RequirementKind.NOTE, rule=rule), _rule_text(rule)) for rule in requirements.notes)
    return lines


def reference_requirements_text(model_config: ModelConfig | None) -> str:
    """Title line plus one line per limit, for the multi-source reference Hover."""
    return reference_requirements_hover(model_config).text


def reference_requirements_hover(model_config: ModelConfig | None,
                                 check: ReferenceCheck | None = None) -> LimitsText:
    """Every requirement line under the title; the lines ``check`` finds broken are marked red."""
    requirements = multi_source_requirements(model_config)
    if requirements is None:
        return LimitsText("")
    lines = _requirement_lines(requirements)
    violated = check.violated if check is not None else frozenset()
    danger = frozenset(index for index, (key, _text) in enumerate(lines) if key in violated)
    title = _T("Multi Source reference limits")
    return LimitsText("\n".join([title, *(text for _key, text in lines)]), danger)


def reference_issues_hover(model_config: ModelConfig | None, issues: tuple[RequirementKey, ...]) -> LimitsText:
    """The requirement lines one reference breaks, all red, under a title saying it does not qualify."""
    requirements = multi_source_requirements(model_config)
    if requirements is None or not issues:
        return LimitsText("")
    texts = {key: text for key, text in _requirement_lines(requirements)}
    body = [_ISSUE_BULLET + texts[key].removeprefix(_RULE_INDENT) for key in issues if key in texts]
    if not body:
        return LimitsText("")
    title = _T("This reference does not meet the input requirements")
    return LimitsText("\n".join([title, *body]), frozenset(range(len(body))))
