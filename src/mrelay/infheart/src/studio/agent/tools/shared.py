"""Trusted Blender tools offered to an external executor in one Genesis chat."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Protocol

from ...refinement.tool_scope import allowed_names, scope
from ...theme_collections import tool_scope as theme_scope
from ...training import tool_scope as training_scope
from .plan_tools import PLAN_MODE_TOOL_NAMES
from ..transcript import ToolCallBlock

if TYPE_CHECKING:
    from ..sessions import Session
    from .blender_scene import BlenderSceneTools
    from .generation_tools import GenerationTools


# These handlers observe state. Skill activation and generation result retrieval update the chat.
_READ_ONLY_SHARED_TOOLS = frozenset({
    "get_infheartos_capabilities",
    "list_generation_models",
    "inspect_attachment",
    "read_attachment",
    "search_attachment",
    "list_attachment",
    "skill_search",
    "skill_read_resource",
    "list_addons",
    "inspect_scene_build",
    "training_inspect_scene",
    "get_theme_collection",
})


class SessionToolProvider(Protocol):
    def get_openai_tools(self, session: Session, /) -> list[dict]: ...


class SharedToolCatalog:
    def __init__(self, scene: BlenderSceneTools | None, generation: GenerationTools | None,
                 providers: tuple[SessionToolProvider | None, ...], development: SessionToolProvider | None,
                 training: SessionToolProvider, themes: SessionToolProvider, skill_registry=None) -> None:
        self.skill_registry = skill_registry
        self.scene = scene
        self.providers = tuple(provider for provider in providers if provider is not None)
        self.generation = generation
        self.development = development
        self.training = training
        self.themes = themes

    def schemas(self, session: Session) -> list[dict]:
        tools = self._session_tools(session)
        if self.skill_registry is None:
            return tools
        from .....native.mcp.turn_catalog import TurnCatalog
        return TurnCatalog.offered(tools, session, self.skill_registry, scope(session))

    def _session_tools(self, session: Session) -> list[dict]:
        bound = scope(session)
        if bound and bound["kind"] == training_scope.TRAINING_SCOPE:
            if training_scope.model_submission_error(session):
                return []
            return [tool for tool in self.training.get_openai_tools(session)
                    if not training_scope.check_call(session, tool["function"]["name"], "{}")]
        allowed = allowed_names(session)
        if allowed == frozenset():
            return []
        if bound and bound["kind"] == theme_scope.KIND:
            providers = (self.themes, self.generation)
            return [tool for provider in providers if provider is not None for tool in provider.get_openai_tools(session)
                    if tool["function"]["name"] in allowed and (
                        tool["function"]["name"] not in theme_scope.GENERATORS.values()
                        or not theme_scope.check(session, tool["function"]["name"], "{}"))]
        tools = self.scene.all_schemas() if self.scene else []
        if session.interaction_mode == "plan" and self.scene is not None:
            scene_reads = self.scene.read_only_tool_names()
            tools = [tool for tool in tools if tool["function"]["name"] in scene_reads]
        if allowed is None:
            for provider in self.providers:
                tools.extend(provider.get_openai_tools(session))
            if self.development and session.acp_development_tools:
                tools.extend(self.development.get_openai_tools(session))
        if self.generation:
            tools.extend(self.generation.get_openai_tools(session))
        if allowed is not None:
            tools = [tool for tool in tools if tool["function"]["name"] in allowed]
        if session.interaction_mode == "plan":
            tools = [tool for tool in tools if tool["function"]["name"] in PLAN_MODE_TOOL_NAMES]
        return tools

    def offers(self, session: Session, name: str) -> bool:
        return any(tool["function"]["name"] == name for tool in self.schemas(session))

    def read_only_tool_names(self) -> frozenset[str]:
        scene_reads = self.scene.read_only_tool_names() if self.scene is not None else frozenset()
        return _READ_ONLY_SHARED_TOOLS | scene_reads

    def file_parameters(self, name: str) -> dict[str, dict]:
        return self.generation.get_file_param_descriptors(name) if self.generation else {}

    @staticmethod
    def owns_generation(session: Session, name: str, arguments: str) -> bool:
        if name not in {"get_generation_task", "import_generated_model"}:
            return True
        try:
            params = json.loads(arguments)
        except ValueError:
            return False
        task_id = params.get("task_id") if isinstance(params, dict) else None
        with session.transcript.lock:
            if (session.tool_scope or {}).get("kind") == theme_scope.KIND:
                return bool(task_id) and task_id == session.tool_scope.get("submitted_task")
            return bool(task_id) and any(
                asset.get("task_id") == task_id for message in session.transcript.messages
                for block in message.blocks if isinstance(block, ToolCallBlock) for asset in block.output_assets
            )
