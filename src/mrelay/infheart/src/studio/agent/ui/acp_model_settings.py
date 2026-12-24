"""Bind an ACP session's advertised options to the Genesis model and reasoning picker."""
from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import quote

from ....i18n import _T
from ....i18n.translations.model_reasoning import CONTEXT as MODEL_REASONING_TCTX
from ..acp.choices import mapped_mode
from .model_reasoning_control import ModelReasoningChoices, Setting

if TYPE_CHECKING:
    from ..acp.options import SelectOption
    from ..runtime.service import AgentService
    from ..sessions import Session


class ACPModelSettings:
    def __init__(self, session: Session, service: AgentService) -> None:
        self.session = session
        self.service = service
        self.options = session.acp_options
        self.model = next((item for item in self.options or () if item.category == "model"), None)
        self.effort = next((item for item in self.options or () if item.category == "thought_level"), None)
        # A mode that follows the chat's permission level and Plan is set there, not here.
        self.other_options = tuple(item for item in self.options or () if item is not self.model
                                   and item is not self.effort and not self.follows_permission(item))
        # Pins belong to this agent's catalog. Only the original values go over ACP.
        self.prefix = "acp/" + quote(session.acp_agent, safe="") + "/"
        self.items = [(self.prefix + key, name) for key, name in self.model.choices] if self.model else []
        self.labels = dict(self.items)
        self.level_names = dict(self.effort.choices) if self.effort else {}
        self.levels = tuple(self.level_names)
        self.automatic = "auto" in self.levels and len(self.levels) > 2
        if self.automatic:
            self.levels = tuple(level for level in self.levels if level != "auto")

    def follows_permission(self, option: SelectOption) -> bool:
        if option.category != "mode":
            return False
        keys = tuple(key for key, _ in option.choices)
        agent_key = self.session.acp_agent
        return bool(mapped_mode(keys, "full", False, agent_key=agent_key)
                    and mapped_mode(keys, "ask", True, agent_key=agent_key))

    def choices(self, running: bool) -> ModelReasoningChoices:
        session = self.session
        if session.acp_options_loading:
            hint = _T("Loading agent settings…")
        elif session.acp_options_error:
            hint = _T(session.acp_options_error)
        elif running:
            hint = _T("Changes are available after this turn finishes.", MODEL_REASONING_TCTX)
        elif self.options is None:
            hint = _T("Loading agent settings…")
        elif not self.model and not self.effort:
            hint = _T("This agent offers no model choices.")
        elif not self.levels:
            hint = _T("This model does not expose adjustable reasoning.", MODEL_REASONING_TCTX)
        else:
            hint = _T("Reasoning levels are supplied by the agent for this model.")
        key = self.prefix + self.model.current if self.model else ""
        return ModelReasoningChoices(key, self.labels.get(key) or session.acp_model_label or _T("Model"),
            self.levels, self.effort.current if self.effort else session.acp_reasoning_level, hint,
            automatic=self.automatic, level_names=self.level_names)

    def open(self) -> None:
        if self.options is None and not self.session.acp_options_error and not self.session.acp_options_loading:
            self.service.configure_acp_session(self.session)

    def option_title(self, option: SelectOption) -> str:
        if option.category == "mode":
            permissions = any(key in {"read-only", "workspace-write", "agent-full-access"}
                              for key, _ in option.choices)
            return _T("Agent permission mode" if permissions else "Agent working mode")
        return _T(option.name)

    @staticmethod
    def option_items(option: SelectOption) -> list[tuple[str, str]]:
        known = {"build": "Build mode", "plan": "Plan", "default": "Default"}
        return [(value, _T(known.get(value, name) if name.casefold() == value else name)) for value, name in option.choices]

    def choose(self, setting: Setting, value: str) -> bool:
        if setting == "model" and self.model and value.startswith(self.prefix):
            return self.service.configure_acp_session(self.session, self.model, value[len(self.prefix):])
        if setting == "level" and self.effort:
            return self.service.configure_acp_session(self.session, self.effort, value)
        return False
