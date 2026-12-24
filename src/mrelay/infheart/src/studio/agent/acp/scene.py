"""An authenticated Blender scene endpoint owned by one external chat and its live turn."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING

from .. import project_context
from ..mcp.builtin_server import BuiltinMCPServer
from ..mcp.client import MCPToolResult
from ..mcp.runtime_env import blender_python_executable
from ..outcomes import trusted_result_assets

if TYPE_CHECKING:
    from ..sessions import Session
    from ..tools.router import AgentToolRouter


class _CallLifetime(threading.Event):
    """Blender's queue and approval overlay both accept a cancellable Event."""

    def __init__(self, request: threading.Event, active: Callable[[], bool]) -> None:
        super().__init__()
        self.request = request
        self.active = active

    def is_set(self) -> bool:
        return super().is_set() or self.request.is_set() or not self.active()

    def wait(self, timeout: float | None = None) -> bool:
        deadline = time.monotonic() + timeout if timeout is not None else float("inf")
        while not self.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self.request.wait(min(0.1, remaining))
        return True


class SceneBridge:
    def __init__(self, session: Session, tools: AgentToolRouter) -> None:
        self.session = session
        self.epoch = project_context.owner_epoch()
        self.tools = tools
        self.server = BuiltinMCPServer(tools=self, read_only_tools=tools.shared.read_only_tool_names())
        self._lock = threading.Lock()
        self._active: Callable[[], bool] | None = None
        self._assets: Callable[[str, list[dict]], None] | None = None
        if not self.server.start(preferred_port=0):
            raise RuntimeError(self.server.error_message)

    def specification(self, *, http: bool) -> dict:
        if http:
            return {"type": "http", "name": "blender_scene", "url": self.server.endpoint,
                    "headers": [{"name": "Authorization", "value": "Bearer " + self.server.token}]}
        python = blender_python_executable()
        if python is None:
            raise RuntimeError("Blender Python is unavailable for the agent's stdio scene connection.")
        return {"name": "blender_scene", "command": str(python),
                "args": ["-I", str(Path(__file__).with_name("scene_stdio.py").resolve())],
                "env": [{"name": "IHO_SCENE_PORT", "value": str(self.server.port)},
                        {"name": "IHO_SCENE_TOKEN", "value": self.server.token}]}

    def begin(self, active: Callable[[], bool], assets: Callable[[str, list[dict]], None]) -> None:
        with self._lock:
            self._active = active
            self._assets = assets

    def end(self) -> None:
        with self._lock:
            self._active = None
            self._assets = None

    def close(self) -> None:
        self.end()
        self.server.stop()

    def get_openai_tools(self, session: None) -> list[dict]:
        return self.tools.shared.schemas(self.session)

    def tool_names(self) -> frozenset[str]:
        return frozenset(tool["function"]["name"] for tool in self.get_openai_tools(None))

    def get_file_param_descriptors(self, tool_name: str) -> dict[str, dict]:
        return self.tools.shared.file_parameters(tool_name)

    def call(self, session: None, tool_name: str, arguments_json: str, cancel: threading.Event,
             *, timeout: float | None) -> MCPToolResult:
        with self._lock:
            owner = self._active
            publish = self._assets

        def active() -> bool:
            with self._lock:
                return owner is not None and owner is self._active and owner()

        if not active():
            return MCPToolResult("Blender scene access requires an active turn in its original project.", is_error=True)
        with project_context.run_owner(self.epoch):
            result = self.tools.call_shared(self.session, tool_name, arguments_json, _CallLifetime(cancel, active),
                                            timeout=timeout)
            assets = trusted_result_assets(self.session, result)
            if assets and publish:
                publish(tool_name, assets)
            return result
