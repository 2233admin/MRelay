from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from ...account.task_auth import TaskAuth
    from ...config.model_registry import ModelConfig
    from ...core.asset_list import MediaType


RuleValue = int | float | str


@dataclass(frozen=True)
class ReferenceRule:
    """One user-facing reference requirement: a translatable message and its format values."""

    message: str
    values: tuple[tuple[str, RuleValue], ...] = ()

    @classmethod
    def of(cls, message: str, **values: RuleValue) -> "ReferenceRule":
        return cls(message, tuple(values.items()))


class ReferenceFacts(Protocol):
    """Facts about one reference the validators judge; each read happens only when a rule asks for it."""

    @property
    def media_type(self) -> "MediaType": ...

    def size_bytes(self) -> int | None: ...

    def image_size(self) -> tuple[int, int] | None: ...

    def video_size(self) -> tuple[int, int] | None: ...

    def duration(self) -> float | None: ...

    def format_supported(self) -> bool: ...


@dataclass(frozen=True)
class ProviderValidationContext:
    """Provider validation context shared by model validators."""

    task_id: str
    auth: "TaskAuth"
    model_config: "ModelConfig"
    params: dict[str, Any]


class ModelValidator(ABC):
    """Base class for model-specific provider validators."""

    def validate_before_submit(self, context: ProviderValidationContext) -> None:
        """Check local inputs before task creation, without rendering or uploading."""
        return

    def reference_rules(self, media_type: "MediaType") -> tuple[ReferenceRule, ...]:
        """Describe the per-file rules this validator enforces on one reference media kind."""
        return ()

    def reference_issues(self, facts: ReferenceFacts) -> tuple[ReferenceRule, ...]:
        """The rules from :meth:`reference_rules` that this one reference breaks."""
        return ()

    def reference_duration_budget(self, media_type: "MediaType") -> tuple[ReferenceRule, float] | None:
        """The total-duration rule of ``media_type`` and its limit in seconds, when the model has one."""
        return None

    @abstractmethod
    def validate(self, context: ProviderValidationContext) -> None:
        """Validate final provider params before request building.

        Validators should raise an exception with a user-facing message when
        the params are invalid.
        """
        pass
