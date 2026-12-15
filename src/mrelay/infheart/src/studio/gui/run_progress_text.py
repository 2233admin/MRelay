"""The running task's progress in words: the task bar's line, the island's summary and the heroes' pointer chips.

``progress_line`` turns ``run_progress.RunProgress`` (or None: no estimate yet) into the phase word, the detail
(time left as a range such as "约 1–2 分钟", "只剩 Leia", or "比平时久 · 正在收尾" once the run passed its
estimate) and the bar's fraction (None: indeterminate, while nothing is estimated).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..agent.visibility.ceremony import estimate_span
from ..agent.visibility.run_progress import RunProgress
from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX

# The phase words in English msgids; the Chinese reads 分析 / 分派 / 建模·生成 / 收尾.
_PHASES = {"analyze": "Analysis", "dispatch": "Dispatch", "build": "Building · generating", "finish": "Wrap-up"}


@dataclass(frozen=True)
class ProgressLine:
    phase: str
    detail: str
    fraction: float | None

    @property
    def text(self) -> str:
        """The whole line, such as "建模·生成 · 约 1–2 分钟"."""
        return " · ".join(part for part in (self.phase, self.detail) if part)

    @property
    def short(self) -> str:
        """The one thing a narrow slot keeps: the detail, else the phase."""
        return self.detail or self.phase


def phase_word(phase: str) -> str:
    message = _PHASES.get(phase, "")
    return _T(message, GUIDE_TCTX) if message else ""


def time_left_text(low: float, high: float) -> str:
    """"约 40 秒", "约 2 分钟" or "约 1–2 分钟"."""
    unit, first, last = estimate_span(low, high)
    if unit == "seconds":
        return _T("About {count} s", GUIDE_TCTX).format(count=first)
    if first == last:
        return _T("About {count} min", GUIDE_TCTX).format(count=first)
    return _T("About {low}–{high} min", GUIDE_TCTX).format(low=first, high=last)


def progress_line(progress: RunProgress | None, *, phase: str = "",
                  name_of: Callable[[str], str] | None = None) -> ProgressLine:
    """The line for a run: ``phase`` stands in while nothing is estimated yet; ``name_of`` turns a hero still
    working (``waiting_on``) into the name to show."""
    if progress is None:
        return ProgressLine(phase_word(phase), "", None)
    fraction = max(0., min(1., progress.fraction))
    if progress.over_estimate:
        # Never a countdown below zero: the run says it takes longer and is wrapping up.
        return ProgressLine("", _T("Longer than usual · wrapping up", GUIDE_TCTX), fraction)
    time_left = time_left_text(*progress.remaining) if progress.remaining is not None else ""
    if len(progress.waiting_on) == 1:
        name = progress.waiting_on[0]
        name = (name_of(name) if name_of is not None else "") or name
        only = _T("Only {name} is left", GUIDE_TCTX).format(name=name)
        return ProgressLine("", " · ".join(part for part in (only, time_left) if part),
                            fraction if progress.remaining is not None else None)
    word = phase_word(progress.phase) or phase_word(phase)
    return ProgressLine(word, time_left, fraction if progress.remaining is not None else None)


__all__ = ["ProgressLine", "phase_word", "progress_line", "time_left_text"]
